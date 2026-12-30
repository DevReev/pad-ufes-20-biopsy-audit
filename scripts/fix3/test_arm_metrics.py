#!/usr/bin/env python3
"""Tests for arm_metrics.py (Paper 0 fix3 per-arm secondary-metric table).

Mac only, aggregate JSON only; no dataset, image, label or per-patient row
is read. Token-shaped literals are built at runtime by concatenation.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
SCRIPT = HERE / "arm_metrics.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import arm_metrics as A  # noqa: E402
import fix3_common as C  # noqa: E402

BACKBONES = ("dinov2ref", "clip", "convnext", "dinov2cx11")
PROTOCOL = ("dinov2ref", "clip", "convnext")
POOLINGS = ("max", "mean")
ARMS = ("A", "B", "C", "A_restricted")
PARTITIONS = tuple("p0-split-%02d" % i for i in range(1, 11))
SALTS = ("b3-fold",) + PARTITIONS
TASK_OF = {
    "dinov2ref": "fix1-t3",
    "clip": "fix1-t4",
    "convnext": "fix1-t5",
    "dinov2cx11": "fix1-t6",
}
METRICS = (
    "auroc",
    "sensitivity",
    "achieved_specificity",
    "calibration_slope",
    "calibration_intercept",
    "auprc",
    "auprc_prevalence_baseline",
)
SUFFIX = {
    "auroc": "auroc",
    "sensitivity": "sensitivity_at_spec_0_90.sensitivity",
    "achieved_specificity": "sensitivity_at_spec_0_90.achieved_specificity",
    "calibration_slope": "calibration.slope",
    "calibration_intercept": "calibration.intercept",
    "auprc": "auprc",
    "auprc_prevalence_baseline": "auprc_prevalence_baseline",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                 encoding="utf-8")
    return p


def _val(bb_idx, salt_idx, pooling_idx, arm_idx, metric):
    if metric == "auroc":
        return round(0.900 - 0.010 * bb_idx + 0.001 * salt_idx
                     + 0.0005 * pooling_idx + 0.002 * arm_idx, 6)
    if metric == "sensitivity":
        return round(0.600 - 0.005 * bb_idx + 0.002 * salt_idx
                     + 0.001 * pooling_idx + 0.003 * arm_idx, 6)
    if metric == "achieved_specificity":
        return round(0.900 + 0.001 * arm_idx + 0.0002 * salt_idx, 6)
    if metric == "calibration_slope":
        return round(1.000 + 0.010 * bb_idx + 0.0003 * salt_idx
                     + 0.002 * pooling_idx + 0.004 * arm_idx, 6)
    if metric == "calibration_intercept":
        return round(-0.300 + 0.020 * bb_idx + 0.0005 * salt_idx
                     + 0.001 * pooling_idx + 0.005 * arm_idx, 6)
    if metric == "auprc":
        return round(0.850 - 0.004 * bb_idx + 0.0002 * salt_idx
                     + 0.001 * arm_idx, 6)
    return round(0.470 + 0.010 * arm_idx, 6)


def _make_config(bb, bb_idx, salt, salt_idx, pooling, pooling_idx):
    cid = "%s__%s__%s" % (bb, salt, pooling)
    arms = {}
    for aidx, arm in enumerate(ARMS):
        arms[arm] = {
            "auroc": _val(bb_idx, salt_idx, pooling_idx, aidx, "auroc"),
            "sensitivity_at_spec_0_90": {
                "sensitivity": _val(bb_idx, salt_idx, pooling_idx, aidx,
                                    "sensitivity"),
                "achieved_specificity": _val(
                    bb_idx, salt_idx, pooling_idx, aidx,
                    "achieved_specificity"),
                "target_specificity": 0.9,
                "threshold_percentile": 90.0,
            },
            "calibration": {
                "slope": _val(bb_idx, salt_idx, pooling_idx, aidx,
                              "calibration_slope"),
                "intercept": _val(bb_idx, salt_idx, pooling_idx, aidx,
                                  "calibration_intercept"),
            },
            "auprc": _val(bb_idx, salt_idx, pooling_idx, aidx, "auprc"),
            "auprc_prevalence_baseline": _val(
                bb_idx, salt_idx, pooling_idx, aidx,
                "auprc_prevalence_baseline"),
            "prevalence": _val(bb_idx, salt_idx, pooling_idx, aidx,
                               "auprc_prevalence_baseline"),
        }
    return {
        "task": "p0-" + TASK_OF[bb],
        "banner": C.BANNER,
        "stamp": C.STAMP,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "status": "OK",
        "config_id": cid,
        "backbone": bb,
        "salt": salt,
        "pooling": pooling,
        "arms": arms,
    }


def build_fixture(tmp_path):
    root = tmp_path / "inputs"
    pins = {k: "0" * 64 for k in (
        "t3_finalize_sha256", "t4_finalize_sha256", "t5_finalize_sha256",
        "t6_finalize_sha256", "t7_finalize_sha256", "t8_finalize_sha256")}
    for bb_idx, bb in enumerate(BACKBONES):
        task = TASK_OF[bb]
        tdir = root / task
        config_entries = []
        for salt_idx, salt in enumerate(SALTS):
            for pooling_idx, pooling in enumerate(POOLINGS):
                cid = "%s__%s__%s" % (bb, salt, pooling)
                obj = _make_config(bb, bb_idx, salt, salt_idx, pooling,
                                   pooling_idx)
                out_p = tdir / "out" / ("%s.json" % cid)
                pulled_p = tdir / "pulled" / "out" / ("%s.json" % cid)
                _write_json(out_p, obj)
                _write_json(pulled_p, obj)
                config_entries.append({
                    "config_id": cid,
                    "status": "OK",
                    "final_json_sha256": _sha(out_p),
                    "source_json_sha256": _sha(pulled_p),
                })
        man = {
            "task": "p0-" + task,
            "banner": C.BANNER,
            "stamp": C.STAMP,
            "backbone": bb,
            "all_complete": True,
        }
        man_p = tdir / "out" / "manifest.json"
        _write_json(man_p, man)
        pman = dict(man)
        pman["pulled"] = True
        pman_p = tdir / "pulled" / "out" / "manifest.json"
        _write_json(pman_p, pman)
        fr = {
            "task": "p0-" + task,
            "banner": C.BANNER,
            "stamp": C.STAMP,
            "aggregate_only_ok": True,
            "allowlist_ok": True,
            "n_configs_finalized": 22,
            "n_protocol_bootstrap_files": 2,
            "configs": config_entries,
            "final_manifest_sha256": _sha(man_p),
            "pulled_manifest_sha256": _sha(pman_p),
        }
        fr_p = tdir / "out" / "finalize_record.json"
        _write_json(fr_p, fr)
        pins["t%d_finalize_sha256" % (bb_idx + 3)] = _sha(fr_p)
    pins_p = tmp_path / "pins.json"
    _write_json(pins_p, pins)
    return root, pins_p


def run_cli(args):
    return subprocess.run([sys.executable, str(SCRIPT)] + list(args),
                          capture_output=True, text=True, timeout=120)


# --------------------------------------------------------------------------- #
# Synthetic fixture: CLI, aggregation, fail-closed
# --------------------------------------------------------------------------- #
def test_synthetic_fixture_end_to_end_and_fail_closed(tmp_path):
    root, pins_p = build_fixture(tmp_path)
    out = tmp_path / "out"
    res = run_cli(["--inputs-root", str(root), "--out-dir", str(out),
                   "--pins-json", str(pins_p)])
    assert res.returncode == 0, res.stderr
    payload = json.loads((out / "arm_metrics.json").read_text())
    cells = payload["cells"]
    assert len(cells) == 32
    assert len(payload["source_files"]) == 80
    cell = [c for c in cells if c["cell_id"] == "dinov2ref__max__A"][0]
    assert cell["labels"] == ["pre-specified"]
    cell_cx = [c for c in cells if c["cell_id"] == "dinov2cx11__mean__C"][0]
    assert cell_cx["labels"] == ["supplementary (seen-pipeline)"]
    vals = [s["value"] for s in cell["metrics"]["auroc"]["sources"]]
    assert len(vals) == 10
    assert abs(cell["metrics"]["auroc"]["mean"] - sum(vals) / 10) < 1e-15
    assert cell["metrics"]["auroc"]["min"] == min(vals)
    assert cell["metrics"]["auroc"]["max"] == max(vals)
    md = (out / "arm_metrics.md").read_text()
    assert C.PROTOCOL_BANNER in md and C.BANNER in md and C.STAMP in md
    assert "dinov2ref__max__A" not in md  # table uses separate columns
    assert "S:dinov2ref__max" in md
    assert "seen before the protocol" in md

    # Fail closed: corrupted config JSON.
    root2, pins2 = build_fixture(tmp_path / "bad")
    cfg = (root2 / "fix1-t4" / "out" / "clip__p0-split-03__mean.json")
    obj = json.loads(cfg.read_text())
    obj["elapsed_s"] = 1.0
    cfg.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    out2 = tmp_path / "out_bad"
    res2 = run_cli(["--inputs-root", str(root2), "--out-dir", str(out2),
                    "--pins-json", str(pins2)])
    assert res2.returncode != 0
    assert "sha256" in res2.stderr
    assert not (out2 / "arm_metrics.json").exists()

    # Fail closed: wrong pin.
    pins_bad = json.loads(pins2.read_text())
    pins_bad["t4_finalize_sha256"] = "f" * 64
    pins_bad_p = tmp_path / "pins_bad.json"
    _write_json(pins_bad_p, pins_bad)
    res3 = run_cli(["--inputs-root", str(root2), "--out-dir", str(out2),
                    "--pins-json", str(pins_bad_p)])
    assert res3.returncode != 0
    assert "anchor sha256 mismatch" in res3.stderr


# --------------------------------------------------------------------------- #
# Real outputs: recompute 3 random cells independently from the JSONs
# --------------------------------------------------------------------------- #
def test_recompute_three_random_cells_independently_from_jsons():
    out_dir = MEDCV / "runs" / "paper0" / "fix3"
    payload = json.loads((out_dir / "arm_metrics.json").read_text())
    md = (out_dir / "arm_metrics.md").read_text()

    all_cells = [(c["backbone"], c["pooling"], c["arm"])
                 for c in payload["cells"]]
    assert len(all_cells) == 32
    assert len(set(all_cells)) == 32
    for bb in BACKBONES:
        for pooling in POOLINGS:
            for arm in ARMS:
                assert (bb, pooling, arm) in all_cells

    rng = random.Random(20261220)
    chosen = rng.sample(all_cells, 3)
    assert len(set(chosen)) == 3

    by_key = {(c["backbone"], c["pooling"], c["arm"]): c
              for c in payload["cells"]}

    for bb, pooling, arm in chosen:
        cell = by_key[(bb, pooling, arm)]
        task = TASK_OF[bb]
        recomputed = {m: [] for m in METRICS}
        expected_sources = []
        for salt in PARTITIONS:
            path = (MEDCV / "runs" / "paper0" / task / "out"
                    / ("%s__%s__%s.json" % (bb, salt, pooling)))
            raw = json.loads(path.read_text(encoding="utf-8"))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            arm_obj = raw["arms"][arm]
            vals = {
                "auroc": arm_obj["auroc"],
                "sensitivity": arm_obj["sensitivity_at_spec_0_90"]
                                   ["sensitivity"],
                "achieved_specificity": arm_obj["sensitivity_at_spec_0_90"]
                                              ["achieved_specificity"],
                "calibration_slope": arm_obj["calibration"]["slope"],
                "calibration_intercept": arm_obj["calibration"]["intercept"],
                "auprc": arm_obj["auprc"],
                "auprc_prevalence_baseline":
                    arm_obj["auprc_prevalence_baseline"],
            }
            for m in METRICS:
                recomputed[m].append(vals[m])
            expected_sources.append((path, sha, salt))
        for m in METRICS:
            vals = recomputed[m]
            exp_mean = sum(vals) / len(vals)
            exp_min = min(vals)
            exp_max = max(vals)
            got = cell["metrics"][m]
            assert abs(got["mean"] - exp_mean) <= 1e-12, (bb, pooling, arm, m)
            assert abs(got["min"] - exp_min) <= 1e-12, (bb, pooling, arm, m)
            assert abs(got["max"] - exp_max) <= 1e-12, (bb, pooling, arm, m)
            assert len(got["sources"]) == 10
            for src, (path, sha, salt) in zip(got["sources"],
                                              expected_sources):
                assert src["path"].endswith(path.name)
                assert src["sha256"] == sha
                assert src["json_path"] == "arms.%s.%s" % (arm, SUFFIX[m])
                assert abs(src["value"] - recomputed[m][
                    PARTITIONS.index(salt)]) <= 1e-12
        # Markdown row matches the JSON cell.
        auroc = cell["metrics"]["auroc"]
        fmt = "%.4f [%.4f, %.4f]" % (auroc["mean"], auroc["min"],
                                     auroc["max"])
        assert fmt in md, fmt
        assert "| %s | %s | %s |" % (bb, pooling, arm) in md
        assert "S:%s__%s" % (bb, pooling) in md


def test_outputs_structure_tags_and_wording():
    out_dir = MEDCV / "runs" / "paper0" / "fix3"
    payload = json.loads((out_dir / "arm_metrics.json").read_text())
    md = (out_dir / "arm_metrics.md").read_text()
    text = (out_dir / "arm_metrics.json").read_text() + md

    assert payload["protocol_sha256"] == C.PROTOCOL_SHA256
    assert payload["task"] == "p0-fix3"
    assert payload["metric_names"] == list(METRICS)
    assert A.T10.assert_aggregate_only(payload, max_list=1000) == []

    # Every value in every cell is tagged with its 10 source files + sha256.
    hashes = {}
    for cell in payload["cells"]:
        assert len(cell["labels"]) >= 1
        for m in METRICS:
            tag = cell["metrics"][m]
            assert set(("mean", "min", "max", "sources")).issubset(tag)
            assert len(tag["sources"]) == 10
            assert tag["min"] <= tag["mean"] <= tag["max"]
            for s in tag["sources"]:
                assert len(s["sha256"]) == 64
                assert int(s["sha256"], 16) >= 0
                if s["path"] not in hashes:
                    p = MEDCV / s["path"]
                    assert p.is_file(), s["path"]
                    hashes[s["path"]] = _sha(p)
                assert hashes[s["path"]] == s["sha256"]
    # 80 unique source config files (4 backbones x 2 poolings x 10 splits).
    assert len(payload["source_files"]) == 80
    assert len(hashes) == 80

    for need in ("Paper 0, frozen protocol v1.0; pre-specified analysis",
                 C.BANNER, C.STAMP, "p0-split-01..10",
                 "supplementary (seen-pipeline)", "AUPRC baseline",
                 "Sens@spec0.90", "Achieved spec", "Cal slope",
                 "Cal intercept"):
        assert need in md, need
    for banned in ("confirmatory", "material", "groundbreaking"):
        assert banned not in text.lower()


def test_token_scan_zero_and_detects_fake_token(tmp_path):
    out = tmp_path / "scan"
    out.mkdir()
    res = run_cli(["--token-scan", "--out-dir", str(out)])
    assert res.returncode == 0, res.stderr
    rep = json.loads((out / "token_scan.json").read_text())
    assert rep["credential_hits"] == 0
    assert rep["token_files_opened"] is False
    assert rep["files_scanned"] >= 1

    fake = "".join(["h", "f", "_"]) + "A" * 24
    (out / "fake_note.txt").write_text("value: " + fake + "\n")
    res2 = run_cli(["--token-scan", "--out-dir", str(out)])
    assert res2.returncode == 1
    rep2 = json.loads((out / "token_scan.json").read_text())
    assert rep2["credential_hits"] == 1
