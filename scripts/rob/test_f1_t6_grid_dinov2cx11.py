#!/usr/bin/env python3
"""test_f1_t6_grid_dinov2cx11.py -- synthetic-fixture tests for the shard.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X:  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:   RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Synthetic fixtures only: no real dataset, metadata, image, features or label
table is read; the local kernel smoke uses a tiny synthetic input tree. The
reference check is exercised against a temporary stub reference directory.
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
import f1_t6_grid_dinov2cx11 as T  # noqa: E402


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text for t6\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    recorded = psha if matching else ("f" * 64)
    fp.write_text("frozen_utc 2026-12-20\nsha256 " + recorded + "\n",
                  encoding="utf-8")
    return pp, fp, psha


def _synthetic_inputs(tmp_path, *, n_pos=8, n_neg=8, dim=3, seed=0,
                      signal=0.25, salts=None, poolings=None,
                      max_iter=40, n_boot=8, wall_cap_s=300.0,
                      protocol_boot_n=25, name="dinov2cx11"):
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
        "n_done_key": None,
        "file_sha256": E.sha256_file(npz_path),
        "file_bytes": int(npz_path.stat().st_size),
        "session_timeout_seconds": 600,
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": E.PROTOCOL_BOOT_SEED,
        "alpha": 0.05,
        "salts": list(salts if salts is not None else T.SALTS),
        "poolings": list(poolings if poolings is not None else T.POOLINGS),
        "max_iter": int(max_iter),
        "protocol_boot_n": int(protocol_boot_n),
        "per_config_bootstrap": False,
    }
    embed = T.build_shard_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="test-slug", synthetic=True, freeze_verified=False,
        task_id=T.TASK_ID, enforce_pins=False,
        metadata_pins={"bytes": len(csv_bytes),
                       "sha256": _sha_text(csv_bytes.decode("utf-8"))})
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
# Backbone config, 22-config enumeration, config id schema, cap guard
# --------------------------------------------------------------------------- #
def test_shard_config_pins_and_22_config_ids():
    cfg = T.dinov2cx11_shard_config()
    assert cfg["name"] == "dinov2cx11" and cfg["dim"] == 768
    assert cfg["feature_key"] == "clean_embed"
    assert cfg["file_bytes"] == 13274198
    assert cfg["file_sha256"] == T.FEATURE_SHA256
    assert cfg["file_sha256"] == (
        "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c")
    assert cfg["n_done_key"] == "n_done"
    assert cfg["expected_shape"] == [2298, 768]
    assert cfg["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert cfg["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert cfg["salts"] == list(E.SALTS)
    assert cfg["poolings"] == ["max", "mean"]
    assert cfg["session_timeout_seconds"] == 2700
    assert cfg["wall_cap_s"] == 2400.0
    assert cfg["per_config_bootstrap"] is False
    assert cfg["protocol_boot_n"] == 5000
    assert cfg["seed"] == 20261220
    assert cfg["max_iter"] == E.MAX_ITER
    assert cfg["gtol"] == E.GTOL and cfg["ftol"] == E.FTOL
    wave = K.enumerate_grid_configs(cfg)
    assert len(wave) == 22
    ids = [c["config_id"] for c in wave]
    assert ids == T.EXPECTED_CONFIG_IDS
    assert len(set(ids)) == 22
    assert ids[0] == "dinov2cx11__b3-fold__max"
    assert ids[1] == "dinov2cx11__b3-fold__mean"
    assert ids[-1] == "dinov2cx11__p0-split-10__mean"
    assert ids[20] == "dinov2cx11__p0-split-10__max"
    for cid in ids:
        assert T.CONFIG_ID_RE.match(cid), cid
    assert not T.CONFIG_ID_RE.match("dinov2cx11__b3-fold__median")
    assert not T.CONFIG_ID_RE.match("dinov2__b3-fold__max")
    assert T.EXPECTED_BOOTSTRAP_NAMES == [
        "protocol_bootstrap__dinov2cx11__max.json",
        "protocol_bootstrap__dinov2cx11__mean.json"]


def test_wall_cap_and_projection_refusals(tmp_path):
    cfg = T.dinov2cx11_shard_config()
    assert T.version_wall_cap_s(0.0) == 2400.0
    assert T.version_wall_cap_s(3000.0) == 1140.0
    assert T.remaining_cap_s(0.0) == T.CAP_S
    try:
        T.remaining_cap_s(T.CAP_S)
        raise AssertionError("exhausted cap accepted")
    except E.EvalError as exc:
        assert exc.code == "cap_exhausted"
    try:
        T.remaining_cap_s(-1.0)
        raise AssertionError("negative elapsed accepted")
    except E.EvalError as exc:
        assert exc.code == "elapsed_prev_s_invalid"
    # honest projection fits the 1.15 CPU-h cap
    proj = T.projection_check(cfg)
    assert proj["n_configs"] == 22
    assert proj["projected_total_s"] == 22 * T.EST_PER_CONFIG_S
    assert proj["would_exceed"] is False
    # an oversized per-config estimate refuses
    try:
        T.projection_check(cfg, est_per_config_s=400.0)
        raise AssertionError("projection over cap accepted")
    except E.EvalError as exc:
        assert exc.code == "projection_exceeds_cap"
    try:
        T.projection_check(cfg, est_per_config_s=0.0)
        raise AssertionError("zero estimate accepted")
    except E.EvalError as exc:
        assert exc.code == "est_per_config_s_invalid"
    # a wall cap above the hard maximum refuses
    try:
        T.dinov2cx11_shard_config(wall_cap_s=3000.0)
        raise AssertionError("over-hard-max wall accepted")
    except E.EvalError as exc:
        assert exc.code == "t6_wall_cap_invalid"
    try:
        T.dinov2cx11_shard_config(session_timeout_seconds=5000)
        raise AssertionError("over-max session timeout accepted")
    except E.EvalError as exc:
        assert exc.code == "t6_session_timeout_invalid"


# --------------------------------------------------------------------------- #
# Emit + dry-run metadata + payload; freeze gate
# --------------------------------------------------------------------------- #
def test_emit_and_dry_run_metadata_and_payload(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = T.dry_run(tmp_path / "rx", kernel_slug="slug-t6-syn",
                    protocol_path=pp, freeze_path=fp,
                    synthetic=True)
    c = rec["checks"]
    assert c["ok"] is True, c
    assert c["compiles"] and c["is_private"]
    assert c["enable_gpu"] is False and c["enable_tpu"] is False
    assert c["enable_internet"] is False
    assert c["kernel_type"] == "script" and c["language"] == "python"
    assert c["session_timeout_seconds"] == 2700
    assert c["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert c["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert c["competition_sources"] == []
    assert c["config_ids_exact"] is True and len(c["n_configs"]) == 22
    assert c["task"] == T.TASK_ID
    assert c["payload_roundtrip"]["ok"] is True
    assert c["embed_payload_files"] == sorted(T.PAYLOAD_FILES)
    assert "f1_t6_grid_dinov2cx11.py" in c["embed_payload_files"]
    assert c["embed_supplementary"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["banner_stamp_in_main"] is True
    assert c["embed_freeze_verified"] is False  # synthetic
    # real freeze gate: matching FREEZE.txt -> verified pins
    rec2 = T.dry_run(tmp_path / "rr", kernel_slug="slug-t6-real",
                     protocol_path=pp, freeze_path=fp, synthetic=False)
    c2 = rec2["checks"]
    assert c2["ok"] is True, c2
    assert c2["embed_freeze_verified"] is True
    assert rec2["protocol_sha256"] == psha == rec2["freeze_sha256"]
    # emit writes main.py + metadata + emit record
    out = tmp_path / "emit"
    e = T.emit_shard(out / "kernel", kernel_slug="slug-t6-real",
                     protocol_path=pp, freeze_path=fp, synthetic=False)
    assert (out / "kernel" / "main.py").is_file()
    assert (out / "kernel" / "kernel-metadata.json").is_file()
    assert e["main_sha256"] == E.sha256_file(out / "kernel" / "main.py")
    meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text())
    assert meta["id"] == "p0author/slug-t6-real"
    assert meta["is_private"] is True


def test_freeze_gate_refusals(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=False)
    # missing FREEZE.txt
    missing = tmp_path / "no-freeze.txt"
    try:
        T.emit_shard(tmp_path / "k1", kernel_slug="s", protocol_path=pp,
                     freeze_path=missing)
        raise AssertionError("missing freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_missing"
    # no recorded sha
    nf = tmp_path / "nf.txt"
    nf.write_text("frozen_utc 2026-12-20\n", encoding="utf-8")
    try:
        T.emit_shard(tmp_path / "k2", kernel_slug="s", protocol_path=pp,
                     freeze_path=nf)
        raise AssertionError("freeze without sha accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_no_recorded_sha256"
    # sha mismatch
    try:
        T.emit_shard(tmp_path / "k3", kernel_slug="s", protocol_path=pp,
                     freeze_path=fp)
        raise AssertionError("mismatched freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    # missing protocol
    try:
        T.emit_shard(tmp_path / "k4", kernel_slug="s",
                     protocol_path=tmp_path / "nope.md", freeze_path=fp)
        raise AssertionError("missing protocol accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_protocol_missing"
    # no kernel written by any refusal path
    for name in ("k1", "k2", "k3", "k4"):
        assert not (tmp_path / name / "main.py").exists()
    # CLI maps freeze refusals to exit code 3
    rc = T.main(["--dry-run", "--out", str(tmp_path / "cli"),
                 "--kernel-slug", "s", "--protocol-path", str(pp),
                 "--freeze-path", str(missing)])
    assert rc == 3


# --------------------------------------------------------------------------- #
# Local kernel smoke: 22 configs, tags, scores, protocol bootstrap, resume
# --------------------------------------------------------------------------- #
def test_kernel_local_smoke_tags_scores_protocol_and_resume(tmp_path):
    s = _synthetic_inputs(tmp_path, n_pos=8, n_neg=8, dim=3, max_iter=40,
                          n_boot=8, protocol_boot_n=25)
    rc = T.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["task"] == T.TASK_ID
    assert manifest["backbone"] == "dinov2cx11"
    assert manifest["n_configs"] == 22
    assert manifest["all_complete"] is True
    assert manifest["completed"] == T.EXPECTED_CONFIG_IDS
    assert manifest["failed"] == [] and manifest["not_run_deadline"] == []
    assert manifest["supplementary_seen_pipeline"] is True
    assert manifest["b3_fold_role"] == T.SEEN_NOTE
    assert manifest["n_supplementary_tagged"] == 22
    assert manifest["banner"] == T.BANNER
    assert manifest["tier_x_banner"] == T.KERNEL_BANNER
    assert manifest["stamp"] == T.STAMP
    assert manifest["protocol_sha256"] == "1" * 64
    assert manifest["freeze_sha256"] == "1" * 64
    assert manifest["per_config_bootstrap"] is False
    assert manifest["protocol_boot_n"] == 25
    by_entry = {e["config_id"]: e for e in manifest["configs"]}
    for cid in T.EXPECTED_CONFIG_IDS:
        p = out_dir / (cid + ".json")
        assert p.is_file(), cid
        obj = json.loads(p.read_text())
        assert obj["status"] == "OK"
        assert obj["task"] == T.TASK_ID
        assert obj["config_id"] == cid
        assert obj["backbone"] == "dinov2cx11"
        assert obj["salt"] == cid.split("__")[1]
        assert obj["pooling"] == cid.split("__")[2]
        assert obj["protocol_sha256"] == "1" * 64
        assert obj["freeze_sha256"] == "1" * 64
        assert obj["features_sha256"] == s["cfg"]["file_sha256"]
        assert obj["feature_dim"] == 3
        assert obj["banner"] == T.BANNER
        assert obj["tier_x_banner"] == T.KERNEL_BANNER
        assert obj["stamp"] == T.STAMP
        assert obj["supplementary_seen_pipeline"] is True
        assert obj["supplementary_note"] == T.SUPPLEMENTARY_NOTE
        if obj["salt"] == T.SEEN_SALT:
            assert obj["seen_excluded_from_primary"] is True
            assert obj["partition_role"] == T.SEEN_NOTE
        else:
            assert obj.get("seen_excluded_from_primary") is None
        assert "identity_applicable" in obj["mechanism"]
        if obj["mechanism"]["identity_applicable"]:
            assert abs(obj["mechanism"]["identity_residual"]) <= 1e-9
        assert E.assert_aggregate_only(obj) == []
        assert by_entry[cid]["json_sha256"] == E.sha256_file(p)
        # label-free score file
        sp = out_dir / "scores" / (cid + ".csv.gz")
        assert sp.is_file()
        info = E.verify_score_file(
            sp,
            expected_counts={a: obj["arm_counts"][a]["n_patients"]
                             for a in E.SCORE_ARMS},
            expected_backbone="dinov2cx11",
            expected_pooling=obj["pooling"], expected_salt=obj["salt"])
        assert info["ok"] is True
        assert info["n_rows"] == sum(obj["arm_counts"][a]["n_patients"]
                                     for a in E.SCORE_ARMS)
        assert by_entry[cid]["score_file"]["sha256"] == info["sha256"]
    for pooling in T.POOLINGS:
        pf = out_dir / ("protocol_bootstrap__dinov2cx11__%s.json" % pooling)
        assert pf.is_file()
        pb = json.loads(pf.read_text())
        assert pb["n_draws"] == 25 and pb["seed"] == E.PROTOCOL_BOOT_SEED
        assert pb["backbone"] == "dinov2cx11" and pb["pooling"] == pooling
        assert pb["partition_salts"] == list(E.PROTOCOL_BOOT_SALTS)
        assert sorted(pb["estimands"]) == sorted(T.REQUIRED_ESTIMANDS)
        for name in T.REQUIRED_ESTIMANDS:
            rec = pb["estimands"][name]
            assert set(("point", "ci", "n_used", "n_dropped",
                        "per_partition_point")).issubset(rec)
            assert sorted(rec["per_partition_point"]) == list(
                E.PROTOCOL_BOOT_SALTS)
            assert T.SEEN_SALT not in rec["per_partition_point"]
        assert E.assert_aggregate_only(pb) == []
    # no private npz in out/
    assert list(out_dir.glob("*.npz")) == []
    assert list((out_dir / "scores").glob("*.npz")) == []
    priv = sorted(p.name for p in s["private_dir"].glob("*.npz"))
    assert priv == sorted(cid + ".npz" for cid in T.EXPECTED_CONFIG_IDS)

    # resume: skip all 22, bytes unchanged, tags idempotent
    bytes_before = {cid: (out_dir / (cid + ".json")).read_bytes()
                    for cid in T.EXPECTED_CONFIG_IDS}
    rc2 = T.kernel_main(s["embed"], env=s["env"])
    assert rc2 == 0
    for cid in T.EXPECTED_CONFIG_IDS:
        assert (out_dir / (cid + ".json")).read_bytes() == bytes_before[cid]
    m2 = json.loads((out_dir / "manifest.json").read_text())
    assert all(e["status"] == "SKIP_COMPLETED" for e in m2["configs"])
    assert m2["skipped_completed"] == T.EXPECTED_CONFIG_IDS
    assert m2["all_complete"] is True
    assert m2["n_supplementary_tagged"] == 0
    assert m2["protocol_bootstrap"]["max"]["status"] == "ok"
    assert m2["protocol_bootstrap"]["mean"]["status"] == "ok"


def test_kernel_deadline_marks_not_run(tmp_path):
    s = _synthetic_inputs(tmp_path, n_pos=8, n_neg=8, dim=3, max_iter=30,
                          n_boot=4, wall_cap_s=1e-6)
    rc = T.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    manifest = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert manifest["all_complete"] is False
    assert manifest["not_run_deadline"] == T.EXPECTED_CONFIG_IDS
    assert manifest["completed"] == []
    assert list(s["out_dir"].glob("dinov2cx11__*.json")) == []
    assert manifest["wall_cap_s"] == 1e-6


# --------------------------------------------------------------------------- #
# Pull verifier: pass + refusals
# --------------------------------------------------------------------------- #
def _stub_arms(auroc=None, counts=None):
    default = {"A": 0.8892051385841199, "B": 0.7900244390135525,
               "C": 0.7832370584314596, "A_restricted": 0.7797489446789603}
    auroc = dict(auroc or default)
    default_counts = {
        "A": {"n_patients": 4, "n_positive_patients": 2,
              "n_negative_patients": 2, "n_images": 6},
        "B": {"n_patients": 3, "n_positive_patients": 2,
              "n_negative_patients": 1, "n_images": 3},
        "C": {"n_patients": 3, "n_positive_patients": 2,
              "n_negative_patients": 1, "n_images": 3},
        "A_restricted": {"n_patients": 3, "n_positive_patients": 2,
                         "n_negative_patients": 1, "n_images": 4},
    }
    counts = {a: dict(v) for a, v in (counts or default_counts).items()}
    arms = {a: {"auroc": float(auroc[a]), "ci": [0.0, 1.0],
                "n_valid_boot": 0}
            for a in E.SCORE_ARMS}
    return arms, counts


def _stub_result(cid, *, proto, freeze, auroc=None, counts=None,
                 status="OK"):
    salt, pooling = cid.split("__")[1], cid.split("__")[2]
    arms, counts = _stub_arms(auroc, counts)
    obj = {
        "banner": T.BANNER, "tier_x_banner": T.KERNEL_BANNER,
        "stamp": T.STAMP, "task": T.TASK_ID,
        "config_id": cid, "backbone": "dinov2cx11", "salt": salt,
        "pooling": pooling, "status": status,
        "protocol_sha256": proto, "freeze_sha256": freeze,
        "metadata_sha256": T.METADATA_SHA256,
        "features_sha256": T.FEATURE_SHA256,
        "feature_dim": 768, "n_boot": 2000, "seed": T.PROTOCOL_BOOT_SEED,
        "alpha": 0.05, "arm_counts": counts, "arms": arms,
        "primary_delta_select": {"point": 0.1, "ci": [0.05, 0.15],
                                 "n_valid_boot": 0},
        "mechanism": {"identity_applicable": True,
                      "identity_residual": 1e-12,
                      "auc_pos_vs_removed_neg": 0.9,
                      "auc_pos_vs_retained_neg": 0.8,
                      "n_removed_negatives": 1, "n_total_negatives": 2},
        "supplementary_seen_pipeline": True,
        "supplementary_note": T.SUPPLEMENTARY_NOTE,
    }
    if salt == T.SEEN_SALT:
        obj["seen_excluded_from_primary"] = True
        obj["partition_role"] = T.SEEN_NOTE
    return obj


def _score_rows(cid, obj):
    salt, pooling = obj["salt"], obj["pooling"]
    rows = []
    for i in range(obj["arm_counts"]["A"]["n_patients"]):
        rows.append(("P%03d" % i, "A", salt, pooling, "dinov2cx11",
                     0.1 + 0.01 * i))
    for arm in ("A_restricted", "B", "C"):
        for i in range(obj["arm_counts"][arm]["n_patients"]):
            rows.append(("P%03d" % i, arm, salt, pooling, "dinov2cx11",
                         0.4 + 0.01 * i))
    return rows


def _stub_protocol(pooling):
    salts = list(E.PROTOCOL_BOOT_SALTS)
    est = {}
    for name in T.REQUIRED_ESTIMANDS:
        est[name] = {
            "point": 0.1, "ci": [0.05, 0.15], "n_used": 5000,
            "n_dropped": 0,
            "per_partition_point": {s: 0.1 for s in salts},
        }
    return {
        "banner": T.BANNER, "tier_x_banner": T.KERNEL_BANNER,
        "supplementary_seen_pipeline": True,
        "stamp": T.STAMP, "task": T.TASK_ID,
        "backbone": "dinov2cx11", "pooling": pooling, "estimands": est,
        "n_draws": T.PROTOCOL_BOOT_N, "seed": T.PROTOCOL_BOOT_SEED,
        "alpha": 0.05, "partition_salts": salts,
        "n_patients_full": 1373, "n_patients_restricted": 783,
    }


def _build_pulled(root, *, proto, freeze, overrides=None):
    root = Path(root)
    out = root / "out"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    entries = []
    for cid in T.EXPECTED_CONFIG_IDS:
        ov = overrides.get(cid, {})
        obj = _stub_result(cid, proto=proto, freeze=freeze,
                           status=ov.get("status", "OK"),
                           auroc=ov.get("auroc"), counts=ov.get("counts"))
        if "mutate" in ov:
            ov["mutate"](obj)
        p = out / (cid + ".json")
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
        sp = out / "scores" / (cid + ".csv.gz")
        E.write_scores_csv_gz(sp, _score_rows(cid, obj))
        entries.append({
            "config_id": cid, "status": "OK",
            "salt": cid.split("__")[1], "pooling": cid.split("__")[2],
            "json_sha256": E.sha256_file(p), "elapsed_s": 1.0,
            "score_file": {"present": True, "verified": True,
                           "sha256": E.sha256_file(sp),
                           "n_rows": sum(obj["arm_counts"][a]["n_patients"]
                                         for a in E.SCORE_ARMS),
                           "arm_counts": {a: obj["arm_counts"][a]["n_patients"]
                                          for a in E.SCORE_ARMS}},
        })
    ev_lines = [
        {"event": "grid_start", "ts": "2026-12-20T00:00:00Z",
         "task": T.TASK_ID, "banner": T.KERNEL_BANNER,
         "backbone": "dinov2cx11", "n_configs": 22},
        {"event": "grid_done", "ts": "2026-12-20T00:10:00Z",
         "task": T.TASK_ID, "banner": T.KERNEL_BANNER, "all_complete": True},
    ]
    ev_bytes = ("\n".join(json.dumps(e, sort_keys=True)
                          for e in ev_lines) + "\n").encode("utf-8")
    (out / "events.jsonl").write_bytes(ev_bytes)
    protocol_info = {}
    for pooling in T.POOLINGS:
        name = "protocol_bootstrap__dinov2cx11__%s.json" % pooling
        pp = out / name
        pp.write_text(json.dumps(_stub_protocol(pooling), indent=2,
                                 sort_keys=True) + "\n", encoding="utf-8")
        protocol_info[pooling] = {"status": "ok", "file": name,
                                  "sha256": E.sha256_file(pp),
                                  "bytes": int(pp.stat().st_size),
                                  "n_draws": T.PROTOCOL_BOOT_N,
                                  "seed": T.PROTOCOL_BOOT_SEED}
    manifest = {
        "banner": T.BANNER, "tier_x_banner": T.KERNEL_BANNER,
        "stamp": T.STAMP, "task": T.TASK_ID,
        "backbone": "dinov2cx11", "n_configs": 22, "all_complete": True,
        "completed": list(T.EXPECTED_CONFIG_IDS), "skipped_completed": [],
        "not_run_deadline": [], "failed": [], "configs": entries,
        "events_file": "events.jsonl",
        "events_sha256": E.sha256_bytes(ev_bytes),
        "events_bytes": len(ev_bytes),
        "wall_over_cap": False, "wall_cap_s": 2400.0,
        "n_boot": 2000, "seed": T.PROTOCOL_BOOT_SEED, "alpha": 0.05,
        "per_config_bootstrap": False, "protocol_boot_n":
            T.PROTOCOL_BOOT_N,
        "protocol_bootstrap": protocol_info,
        "supplementary_seen_pipeline": True,
        "b3_fold_role": T.SEEN_NOTE,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (root / "slug.log").write_text("kernel log line\n", encoding="utf-8")
    return root


def _rewrite_config(pulled, cid, mutate):
    cp = Path(pulled) / "out" / (cid + ".json")
    obj = json.loads(cp.read_text())
    mutate(obj)
    cp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    new_sha = E.sha256_file(cp)

    mp = Path(pulled) / "out" / "manifest.json"
    m = json.loads(mp.read_text())
    for e in m["configs"]:
        if e["config_id"] == cid:
            e["json_sha256"] = new_sha
    mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")


def test_verify_pulled_pass_and_refusals(tmp_path):
    pulled = _build_pulled(tmp_path / "pulled", proto="a" * 64,
                           freeze="a" * 64)
    verify = T.verify_pulled(pulled)
    assert verify["ok"] is True, verify["problems"]
    c = verify["checks"]
    assert c["allowlist_ok"] and c["all_22_configs_ok"]
    assert c["all_22_score_files_ok"] and c["supplementary_tags_ok"]
    assert c["mechanism_identity_ok"] and c["protocol_bootstrap_ok"]
    assert c["events_aggregate_only"] and c["manifest_aggregate_only"]
    assert c["events_sha_matches_manifest"] and c["no_extra_json"]
    assert c["no_extra_score_files"]
    assert len(verify["files"]) == 22 + 22 + 2 + 3

    # missing score file
    bad = tmp_path / "bad_missing_score"
    shutil.copytree(pulled, bad)
    (bad / "out" / "scores" /
     (T.EXPECTED_CONFIG_IDS[0] + ".csv.gz")).unlink()
    assert T.verify_pulled(bad)["checks"]["all_22_score_files_ok"] is False
    # tampered score file (sha vs manifest mismatch)
    bad2 = tmp_path / "bad_tamper_score"
    shutil.copytree(pulled, bad2)
    sp = bad2 / "out" / "scores" / (T.EXPECTED_CONFIG_IDS[0] + ".csv.gz")
    rows = _score_rows(T.EXPECTED_CONFIG_IDS[0],
                       json.loads((bad2 / "out" /
                                   (T.EXPECTED_CONFIG_IDS[0] + ".json")
                                   ).read_text()))
    E.write_scores_csv_gz(sp, rows[:-1])
    assert T.verify_pulled(bad2)["checks"]["all_22_score_files_ok"] is False
    # private npz pulled
    bad3 = tmp_path / "bad_npz"
    shutil.copytree(pulled, bad3)
    (bad3 / "out" / "private.npz").write_bytes(b"x")
    assert T.verify_pulled(bad3)["checks"]["allowlist_ok"] is False
    # extra json
    bad4 = tmp_path / "bad_extra_json"
    shutil.copytree(pulled, bad4)
    (bad4 / "out" / "extra.json").write_text("{}", encoding="utf-8")
    assert T.verify_pulled(bad4)["checks"]["no_extra_json"] is False
    # status not OK
    bad5 = tmp_path / "bad_status"
    shutil.copytree(pulled, bad5)
    _rewrite_config(bad5, T.EXPECTED_CONFIG_IDS[0],
                    lambda o: o.update(status="ERROR"))
    assert T.verify_pulled(bad5)["checks"]["all_22_configs_ok"] is False
    # missing supplementary flag
    bad6 = tmp_path / "bad_flag"
    shutil.copytree(pulled, bad6)
    _rewrite_config(bad6, T.EXPECTED_CONFIG_IDS[0],
                    lambda o: o.pop("supplementary_seen_pipeline", None))
    assert T.verify_pulled(bad6)["checks"]["supplementary_tags_ok"] is False
    # mechanism residual above tolerance
    bad7 = tmp_path / "bad_mech"
    shutil.copytree(pulled, bad7)
    _rewrite_config(
        bad7, T.EXPECTED_CONFIG_IDS[0],
        lambda o: o["mechanism"].update(identity_residual=1e-6))
    assert T.verify_pulled(bad7)["checks"]["mechanism_identity_ok"] is False
    # wrong bootstrap draw count
    bad8 = tmp_path / "bad_boot"
    shutil.copytree(pulled, bad8)
    bp = bad8 / "out" / T.EXPECTED_BOOTSTRAP_NAMES[0]
    obj = json.loads(bp.read_text())
    obj["n_draws"] = 4999
    bp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    assert T.verify_pulled(bad8)["checks"]["protocol_bootstrap_ok"] is False
    # b3-fold seen tag missing
    bad9 = tmp_path / "bad_seen"
    shutil.copytree(pulled, bad9)
    _rewrite_config(
        bad9, "dinov2cx11__b3-fold__max",
        lambda o: o.pop("seen_excluded_from_primary", None))
    assert T.verify_pulled(bad9)["checks"]["supplementary_tags_ok"] is False


# --------------------------------------------------------------------------- #
# Finalize + reference check
# --------------------------------------------------------------------------- #
def _stub_reference_dir(tmp_path, base=0.0):
    ref = tmp_path / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    for cid in T.EXPECTED_CONFIG_IDS:
        salt, pooling = cid.split("__")[1], cid.split("__")[2]
        arms, _ = _stub_arms()
        for arm in E.SCORE_ARMS:
            arms[arm]["auroc"] = float(arms[arm]["auroc"]) + float(base)
        obj = {"arms": arms, "salt": salt, "pooling": pooling}
        name = E.config_id_of("dinov2", salt, pooling) + ".json"
        (ref / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
    return ref


def test_finalize_pass_and_reference_check(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    pulled = _build_pulled(tmp_path / "pulled", proto=psha, freeze=psha)
    ref = _stub_reference_dir(tmp_path)
    out_dir = tmp_path / "final"
    rec = T.finalize_shard(pulled, out_dir, kernel_slug="slug-t6",
                           kernel_version=3, protocol_path=pp,
                           freeze_path=fp, reference_dir=ref)
    assert rec["ok"] is True, rec["problems"]
    assert rec["reference"]["ok"] is True
    assert rec["reference"]["max_abs_diff"] == 0.0
    assert rec["reference"]["n_ok"] == 22
    assert rec["reference"]["differences"] == []
    assert rec["finalize"]["n_configs_finalized"] == 22
    assert rec["finalize"]["n_score_files_verified"] == 22
    assert rec["finalize"]["n_protocol_bootstrap_files"] == 2
    assert (out_dir / "verify_record.json").is_file()
    assert (out_dir / "reference_check.json").is_file()
    assert (out_dir / "finalize_record.json").is_file()
    p = json.loads((out_dir / (T.EXPECTED_CONFIG_IDS[0] + ".json")).read_text())
    assert p["kernel_slug"] == "slug-t6" and p["kernel_version"] == 3
    assert p["supplementary_seen_pipeline"] is True
    # re-finalize over an existing out/ must not trip on its own records
    rec_again = T.finalize_shard(pulled, out_dir, kernel_slug="slug-t6",
                                 kernel_version=3, protocol_path=pp,
                                 freeze_path=fp, reference_dir=ref)
    assert rec_again["ok"] is True, rec_again["problems"]


def test_reference_check_detects_drift_and_missing(tmp_path):
    ref = _stub_reference_dir(tmp_path)
    out_dir = tmp_path / "final"
    out_dir.mkdir()
    for cid in T.EXPECTED_CONFIG_IDS:
        obj = _stub_result(cid, proto="a" * 64, freeze="a" * 64)
        (out_dir / (cid + ".json")).write_text(
            json.dumps(obj, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    ok = T.reference_check_all(out_dir, reference_dir=ref)
    assert ok["ok"] is True and ok["max_abs_diff"] == 0.0
    # drift of 1e-5 on one arm of one config (above 1e-6)
    cid = "dinov2cx11__p0-split-03__mean"
    obj = json.loads((out_dir / (cid + ".json")).read_text())
    obj["arms"]["B"]["auroc"] += 1e-5
    (out_dir / (cid + ".json")).write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    drift = T.reference_check_all(out_dir, reference_dir=ref)
    assert drift["ok"] is False
    assert drift["n_ok"] == 21
    assert any(cid in d for d in drift["differences"])
    per = {r["config_id"]: r for r in drift["per_config"]}
    assert per[cid]["max_abs_diff"] > T.REFERENCE_TOL
    # missing reference file
    ref2 = _stub_reference_dir(tmp_path / "ref2")
    (ref2 / "dinov2__b3-fold__max.json").unlink()
    miss = T.reference_check_all(out_dir, reference_dir=ref2)
    assert miss["ok"] is False
    assert miss["missing_reference_files"] == ["dinov2__b3-fold__max.json"]


# --------------------------------------------------------------------------- #
# Token scan + banner/stamp + banned wording/imports
# --------------------------------------------------------------------------- #
def test_token_scan_patterns_and_zero_over_touched_files(tmp_path):
    scan = T.token_scan([Path(__file__).resolve(),
                         HERE / "f1_t6_grid_dinov2cx11.py"],
                        out_path=tmp_path / "token_scan.json")
    assert scan["credential_hits"] == 0
    assert scan["token_files_opened"] is False
    assert (tmp_path / "token_scan.json").is_file()
    hit = K.token_shape_scan_texts({
        "fake": "x = 'hf_" + "A" * 24 + "'\n"})
    assert hit["credential_hits"] >= 1
    assert hit["token_files_opened"] is False


def test_banner_stamp_and_no_banned_wording_or_imports():
    src = (HERE / "f1_t6_grid_dinov2cx11.py").read_text(encoding="utf-8")
    assert T.BANNER == "Paper 0, frozen protocol v1.0; pre-specified analysis"
    assert T.TIER_X == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert T.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert T.TASK_ID == "p0-fix1-t6"
    lowered = src.lower()
    for word in ("novel", "groundbreaking", "state-of-the-art"):
        assert word not in lowered
    for mod in ("requests", "urllib", "http.client", "subprocess"):
        assert ("import " + mod) not in src
    assert "clean_embed" in src
    assert "supplementary (seen-pipeline)" in src
    assert "SEEN, excluded from primary" in src
