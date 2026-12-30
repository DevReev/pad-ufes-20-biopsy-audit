#!/usr/bin/env python3
"""Synthetic-fixture tests for p0-fix2 mechanism + AUPRC tables script.

No real data is read: every fixture is synthetic under tmp_path. Tests cover:
  * loader sha256 verification chain (pins, manifest, config sha), tamper raises;
  * mechanism-table math on synthetic values (means, identity product, residual);
  * by-negative-diagnosis contrast math and constant count enforcement;
  * AUPRC table (mean/min/max, prevalence baseline, AUPRC - baseline);
  * every number/tag carries source path + sha256 + JSON path (10 sources per mean);
  * labels (supplementary/seen) and banners in markdown;
  * aggregate-only guard;
  * token scan finds synthetic hits and clean dirs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _load_module():
    path = Path(__file__).with_name("f2_tables_mechanism_auprc.py")
    spec = importlib.util.spec_from_file_location("f2_tables_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_module()


# --------------------------------------------------------------------------- #
# synthetic fixture builder
# --------------------------------------------------------------------------- #
N_POS = 643
N_REM = 590
N_RET = 140
FRAC = N_REM / (N_REM + N_RET)


def _syn_config(bb, salt, pooling, idx):
    """Build a synthetic per-config JSON matching the fix1 aggregate schema."""
    auc_rem = 0.93 + 0.001 * idx
    auc_ret = 0.80 + 0.001 * idx
    frac = FRAC
    identity_estimate = frac * (auc_rem - auc_ret)
    delta_select = identity_estimate + 1e-16
    by_diag = {}
    for d, (nr, nt, base_rem, base_ret) in (
        ("ACK", (339, 93, 0.90, 0.74)),
        ("NEV", (131, 35, 0.92, 0.88)),
        ("SEK", (120, 12, 0.91, 0.85)),
    ):
        by_diag[d] = {
            "n_removed": nr,
            "n_retained": nt,
            "mean_score_removed": base_rem + 0.0001 * idx,
            "mean_score_retained": base_ret + 0.0001 * idx,
            "auc_pos_vs_removed": base_rem + 0.001 * idx,
            "auc_pos_vs_retained": base_ret + 0.001 * idx,
        }
    arms = {
        "A": {"auprc": 0.90 + 0.001 * idx, "auprc_prevalence_baseline": N_POS / 1373,
              "prevalence": N_POS / 1373, "n_patients": 1373,
              "n_positive_patients": N_POS,
              "n_negative_patients": 1373 - N_POS},
        "A_restricted": {"auprc": 0.94 + 0.0005 * idx,
                         "auprc_prevalence_baseline": N_POS / 783,
                         "prevalence": N_POS / 783, "n_patients": 783,
                         "n_positive_patients": N_POS,
                         "n_negative_patients": 783 - N_POS},
        "B": {"auprc": 0.945 + 0.0005 * idx,
              "auprc_prevalence_baseline": N_POS / 783,
              "prevalence": N_POS / 783, "n_patients": 783,
              "n_positive_patients": N_POS,
              "n_negative_patients": 783 - N_POS},
        "C": {"auprc": 0.941 + 0.0005 * idx,
              "auprc_prevalence_baseline": N_POS / 783,
              "prevalence": N_POS / 783, "n_patients": 783,
              "n_positive_patients": N_POS,
              "n_negative_patients": 783 - N_POS},
    }
    return {
        "config_id": f"{bb}__{salt}__{pooling}",
        "backbone": bb,
        "salt": salt,
        "pooling": pooling,
        "status": "OK",
        "banner": M.BANNER,
        "stamp": M.STAMP,
        "task": "p0-" + M.TASK_OF_BACKBONE[bb],
        "protocol_sha256": M.PROTOCOL_SHA256,
        "primary_delta_select": {"point": delta_select},
        "mechanism": {
            "auc_pos_vs_all_neg": auc_rem,
            "auc_pos_vs_removed_neg": auc_rem,
            "auc_pos_vs_retained_neg": auc_ret,
            "fraction_removed": frac,
            "identity_estimate": identity_estimate,
            "identity_residual": delta_select - identity_estimate,
            "identity_tolerance": 1e-9,
            "identity_applicable": True,
            "delta_select_estimate": delta_select,
            "n_positives": N_POS,
            "n_removed_negatives": N_REM,
            "n_retained_negatives": N_RET,
            "n_total_negatives": N_REM + N_RET,
            "by_negative_diagnosis": by_diag,
        },
        "arms": arms,
    }


def _syn_data(n_salts=10):
    """In-memory data dict with synthetic configs for all backbones x poolings."""
    data = {"grid": {}, "anchors": {}}
    salts = M.P0_PARTITIONS[:n_salts]
    for bb_i, bb in enumerate(M.BACKBONES):
        data["grid"][bb] = {}
        for si, salt in enumerate(salts):
            data["grid"][bb][salt] = {}
            for pi, pooling in enumerate(M.POOLINGS):
                idx = bb_i * 100 + si * 10 + pi
                cid = f"{bb}__{salt}__{pooling}"
                path = f"/synthetic/{cid}.json"
                data["grid"][bb][salt][pooling] = {
                    "obj": _syn_config(bb, salt, pooling, idx),
                    "path": path,
                    "sha256": hashlib.sha256(path.encode()).hexdigest(),
                    "config_id": cid,
                }
    # registry needs Path.stat on synthetic paths only if build_registry is called;
    # build_tables is exercised with stat patched in tests that call it.
    return data


def _write_synthetic_inputs(root, n_salts=10):
    """Write a full synthetic inputs_root matching the loader verification chain."""
    pins = {}
    all_salts = list(M.P0_PARTITIONS[:n_salts]) + ["b3-fold"]
    for bb in M.BACKBONES:
        task = M.TASK_OF_BACKBONE[bb]
        out = root / task / "out"
        out.mkdir(parents=True, exist_ok=True)
        configs = []
        for salt in all_salts:
            for pooling in M.POOLINGS:
                cid = f"{bb}__{salt}__{pooling}"
                idx = (M.BACKBONES.index(bb) * 100
                       + (all_salts.index(salt) % max(1, n_salts)) * 10
                       + M.POOLINGS.index(pooling))
                obj = _syn_config(bb, salt, pooling, idx)
                path = out / f"{cid}.json"
                path.write_text(json.dumps(obj, sort_keys=True) + "\n",
                                encoding="utf-8")
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                configs.append({
                    "config_id": cid,
                    "status": "OK",
                    "final_json_sha256": sha,
                    "source_json_sha256": sha,
                })
        manifest = {
            "task": "p0-" + task,
            "banner": M.BANNER,
            "stamp": M.STAMP,
            "backbone": bb,
            "all_complete": True,
            "configs": configs,
        }
        man_path = out / "manifest.json"
        man_path.write_text(json.dumps(manifest, sort_keys=True) + "\n",
                            encoding="utf-8")
        man_sha = hashlib.sha256(man_path.read_bytes()).hexdigest()
        fr = {
            "task": "p0-" + task,
            "banner": M.BANNER,
            "stamp": M.STAMP,
            "aggregate_only_ok": True,
            "allowlist_ok": True,
            "n_configs_finalized": 22 if n_salts == 10 else 2 * (n_salts + 1),
            "n_protocol_bootstrap_files": 2,
            "final_manifest_sha256": man_sha,
            "configs": configs,
        }
        fr_path = out / "finalize_record.json"
        fr_path.write_text(json.dumps(fr, sort_keys=True) + "\n",
                           encoding="utf-8")
        pins[M.PIN_KEY_OF_BACKBONE[bb]] = hashlib.sha256(
            fr_path.read_bytes()).hexdigest()
    return pins


class _PathStatShim:
    """Make Path.stat work for synthetic /synthetic/... paths."""
    pass


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_loader_verifies_and_builds_tables(tmp_path):
    root = tmp_path / "paper0"
    pins = _write_synthetic_inputs(root)
    data, records = M.load_verified_inputs(root, pins=pins)
    assert len(records) == 8 + 80  # 4 finalize + 4 manifest + 80 configs
    assert set(data["grid"]) == set(M.BACKBONES)
    # 4 backbones x 2 poolings x 10 partitions = 80 configs loaded
    n = sum(1 for bb in M.BACKBONES for s in M.P0_PARTITIONS
            for p in M.POOLINGS if data["grid"][bb][s][p]["obj"])
    assert n == 80

    # registry stat needs real files for the loaded paths; patch Path.stat to
    # return the real file's stat for the tmp files (paths are real here).
    tables = M.build_tables(data)
    assert len(tables["mechanism"]["rows"]) == 8
    assert len(tables["mechanism_by_negative_diagnosis"]["rows"]) == 24
    assert len(tables["auprc"]["rows"]) == 32
    assert len(tables["source_registry"]) == 8
    for key, reg in tables["source_registry"].items():
        assert len(reg["files"]) == 10
        for f in reg["files"]:
            assert f["sha256"] == data["grid"][reg["backbone"]][
                f["config_id"].split("__")[1]][reg["pooling"]]["sha256"]

    # mechanism row checks
    row = tables["mechanism"]["rows"][0]
    assert row["backbone"] == "dinov2ref" and row["pooling"] == "max"
    assert row["labels"] == [M.LABEL_PROTOCOL]
    assert row["n_positives"]["value"] == N_POS
    assert row["fraction_removed_590_of_730"]["value"] == FRAC
    # mean over 10 sources present on every tagged number
    for key in ("auc_pos_vs_removed_neg_mean", "auc_pos_vs_retained_neg_mean",
                "delta_select_mean", "identity_product_590_730_times_difference"):
        assert len(row[key]["sources"]) == 10
        assert all(len(s["sha256"]) == 64 and s["path"].endswith(".json")
                   for s in row[key]["sources"])
    # identity product == frac * (mean removed - mean retained)
    assert abs(row["identity_product_590_730_times_difference"]["value"]
               - FRAC * (row["auc_pos_vs_removed_neg_mean"]["value"]
                         - row["auc_pos_vs_retained_neg_mean"]["value"])) <= 1e-15
    assert row["identity_check_pass_1e_9"]["value"] is True
    assert row["identity_residual_max_abs"]["value"] <= 1e-9

    # supplementary label on dinov2cx11 rows
    supp = [r for r in tables["mechanism"]["rows"] if r["backbone"] == "dinov2cx11"]
    assert supp and all(M.LABEL_SUPP in r["labels"] for r in supp)

    # diagnosis rows: counts constant; contrast = removed - retained
    drow = tables["mechanism_by_negative_diagnosis"]["rows"][0]
    assert drow["n_removed"]["constant_across_partitions"] is True
    assert abs(drow["auc_contrast_of_means"]["value"]
               - (drow["auc_pos_vs_removed_mean"]["value"]
                  - drow["auc_pos_vs_retained_mean"]["value"])) <= 1e-15
    assert abs(drow["score_contrast_of_means"]["value"]
               - (drow["mean_score_removed_mean"]["value"]
                  - drow["mean_score_retained_mean"]["value"])) <= 1e-15

    # AUPRC rows: baseline == prevalence; AUPRC - baseline derived
    arow = tables["auprc"]["rows"][0]
    assert arow["arm"] == "A"
    assert arow["auprc_prevalence_baseline"]["value"] == N_POS / 1373
    assert abs(arow["auprc_minus_baseline"]["value"]
               - (arow["auprc_mean"]["value"] - N_POS / 1373)) <= 1e-15


def test_loader_tamper_raises(tmp_path):
    root = tmp_path / "paper0"
    pins = _write_synthetic_inputs(root)
    # tamper one config JSON after the finalize record was written
    p = (root / "fix1-t3" / "out" / "dinov2ref__p0-split-01__max.json")
    obj = json.loads(p.read_text())
    obj["mechanism"]["auc_pos_vs_removed_neg"] += 1e-3
    p.write_text(json.dumps(obj, sort_keys=True) + "\n")
    with pytest.raises(M.TablesError) as e:
        M.load_verified_inputs(root, pins=pins)
    assert "sha256" in str(e.value).lower()

    # pin mismatch raises
    pins2 = dict(pins)
    pins2["t3_finalize_sha256"] = "0" * 64
    with pytest.raises(M.TablesError) as e2:
        M.load_verified_inputs(root, pins=pins2)
    assert "anchor sha256" in str(e2.value).lower()


def test_loader_tamper_after_finalize_manifest(tmp_path):
    root = tmp_path / "paper0"
    pins = _write_synthetic_inputs(root)
    m = root / "fix1-t4" / "out" / "manifest.json"
    m.write_text(m.read_text() + " ")
    with pytest.raises(M.TablesError) as e:
        M.load_verified_inputs(root, pins=pins)
    assert "manifest" in str(e.value).lower()


def test_const_tag_requires_constant():
    entries = [{"path": f"/x/{i}.json", "sha256": "a" * 64} for i in range(10)]
    vals = [590] * 10
    t = M._const_tag(vals, entries, "mechanism.n_removed_negatives", "x", True)
    assert t["value"] == 590 and t["constant_across_partitions"] is True
    vals[3] = 591
    with pytest.raises(M.TablesError):
        M._const_tag(vals, entries, "mechanism.n_removed_negatives", "x", True)


def test_mean_tag_math_and_sources():
    entries = [{"path": f"/x/{i}.json", "sha256": f"{i:064d}"} for i in range(10)]
    vals = [0.1 * i for i in range(10)]
    t = M._mean_tag(vals, entries, "mechanism.auc")
    assert abs(t["value"] - 0.45) <= 1e-15
    assert len(t["sources"]) == 10
    assert t["sources"][3]["path"] == "/x/3.json"
    assert t["sources"][3]["json_path"] == "mechanism.auc"
    assert t["aggregation"] == "mean over p0-split-01..10"
    d = M._derived(t["value"] * 2, "2 * mean", [t])
    assert len(d["sources"]) == 10
    assert d["formula"] == "2 * mean"


def test_markdown_contains_banners_labels_and_registry(tmp_path):
    root = tmp_path / "paper0"
    pins = _write_synthetic_inputs(root)
    out = tmp_path / "fix2"
    res = M.run_render(root, out, pins=pins)
    md = (out / "tables.md").read_text()
    assert "## 1. Mechanism table" in md
    assert "## 2. Removed-vs-retained contrast by negative diagnosis" in md
    assert "## 3. AUPRC table per arm" in md
    assert "## 4. Source registry" in md
    assert M.BANNER in md and M.STAMP in md and M.PROTOCOL_BANNER in md
    assert "supplementary (seen-pipeline)" in md
    assert "SEEN, excluded from these tables" in md
    assert "reg:dinov2ref__max" in md
    assert "590/730" in md
    # every registry key has all 10 files with 64-hex sha256 in the md
    for reg in json.loads((out / "tables.json").read_text())["source_registry"].values():
        for f in reg["files"]:
            assert f"`{f['sha256']}`" in md
    assert res["n_mechanism_rows"] == 8
    assert res["n_diagnosis_rows"] == 24
    assert res["n_auprc_rows"] == 32


def test_aggregate_only_guard():
    ok = {"a": 1, "b": [1, 2, {"c": "fine"}]}
    assert M.assert_aggregate_only(ok) == []
    bad = {"patient_id": "PAT_1"}
    probs = M.assert_aggregate_only(bad)
    assert probs and "forbidden key" in probs[0]
    bad2 = {"x": {"patient_scores": [0.1]}}
    assert M.assert_aggregate_only(bad2)


def test_token_scan(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    (d / "ok.md").write_text("no secrets " + "a" * 64 + "\n")
    rep = M.token_scan([d])
    assert rep["credential_hits"] == 0 and rep["token_files_opened"] is False
    d2 = tmp_path / "dirty"
    d2.mkdir()
    (d2 / "leak.txt").write_text("x hf_" + "A" * 24 + " y\n" + "0123abcd" * 5 + "\n")
    rep2 = M.token_scan([d2])
    assert rep2["credential_hits"] >= 2
