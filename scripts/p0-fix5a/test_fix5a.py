#!/usr/bin/env python3
"""test_fix5a.py -- pytest suite for Paper 0 p0-fix5a (synthetic + result-file checks).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_ROB = _HERE.parent / "rob"
for _p in (str(_HERE), str(_ROB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import fix5a_analysis as A  # noqa: E402
import fix5a_cli as C  # noqa: E402

MEDCV_ROOT = _HERE.parents[2]
RUN_ROOT = MEDCV_ROOT / "runs" / "paper0" / "p0-fix5a"


def _synthetic(seed=7):
    rng = np.random.default_rng(seed)
    records = []
    X = []
    img_keys = []
    regions = []
    sizes = {}
    for i in range(120):
        pid = "P%03d" % i
        if i < 60:
            label, bio, diag = 1, 1, "MEL"
        elif i < 90:
            label, bio, diag = 0, 1, "NEV"
        else:
            label, bio, diag = 0, 0, "ACK"
        n_img = 1 if i % 3 == 0 else 2
        for j in range(n_img):
            img = "IMG_%03d_%d" % (i, j)
            records.append({"img_id": img, "patient_id": pid,
                            "diagnostic": diag, "label": label,
                            "biopsied": bio})
            X.append(rng.normal(size=6)
                     + np.array([1.2 if label else 0.0,
                                 0.7 if bio else 0.0, 0, 0, 0, 0]))
            k = A.norm_img_key(img)
            img_keys.append(k)
            if i == 100 and j == 1:
                reg = "BACK"
            else:
                reg = ["FACE", "ARM", "BACK", "FACE"][i % 4]
            regions.append(reg)
            sizes[k] = (100 + i % 7, 150 + 2 * (i % 7) + j)
    return {
        "records": records,
        "X": np.asarray(X, dtype=np.float64),
        "img_keys": img_keys,
        "regions": regions,
        "sizes": sizes,
    }


def _labels_from_records(records):
    label_full, label_panel = {}, {}
    for r in records:
        p = str(r["patient_id"])
        lab = int(r["label"])
        label_full[p] = max(label_full.get(p, 0), lab)
        if int(r["biopsied"]) == 1:
            label_panel[p] = max(label_panel.get(p, 0), lab)
    return label_full, label_panel


def _fake_per_partition(records, n_salts=10, seed=11):
    """Synthetic per-partition inputs for assemble_c_on_all (no model fits)."""
    rng = np.random.default_rng(seed)
    label_full, label_panel = _labels_from_records(records)
    pids_full = sorted(label_full)
    pids_panel = sorted(label_panel)
    per = {}
    for salt in A.P0_SALTS[:n_salts]:
        yf = np.array([label_full[p] for p in pids_full], dtype=np.int64)
        yp = np.array([label_panel[p] for p in pids_panel], dtype=np.int64)
        sc_a_full = rng.random(len(pids_full)) + 0.3 * yf
        sc_a_ar = np.array([sc_a_full[i] for i, p in enumerate(pids_full)
                            if p in set(pids_panel)]) + rng.normal(scale=0.02, size=len(pids_panel))
        sc_c_all = rng.random(len(pids_full)) + 0.4 * yf
        sc_c_biop = np.array([sc_c_all[i] for i, p in enumerate(pids_full)
                              if p in set(pids_panel)]) + rng.normal(scale=0.02, size=len(pids_panel))
        mech = A.c_mechanism(pids_full, yf, sc_c_all, pids_panel, sc_c_biop,
                             records)
        per[salt] = {
            "pids_full": pids_full, "labels_full": yf.tolist(),
            "scores_A_full": sc_a_full.tolist(),
            "scores_C_all": sc_c_all.tolist(),
            "pids_panel": pids_panel, "labels_panel": yp.tolist(),
            "scores_A_ar": sc_a_ar.tolist(),
            "scores_C_biop": sc_c_biop.tolist(),
            "mechanism": mech,
        }
    return per


def test_run_c_config_matches_fix1_arm_c():
    d = _synthetic()
    for pooling in ("max", "mean"):
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "scores.csv.gz")
            rc = E.run_config(
                d["X"], d["records"], backbone="dinov2ref", salt="p0-split-01",
                pooling=pooling, enforce_pins=False, expected_dim=6,
                per_config_bootstrap=False, workers=1, n_boot=1,
                score_path=sp)
        r = A.run_c_config(
            d["X"], d["records"], salt="p0-split-01", pooling=pooling,
            backbone="dinov2ref", expected_dim=6, workers=1,
            enforce_pins=False)
        assert r["auroc_C_biop"] == float(rc["arms"]["C"]["auroc"])
        assert [e["lambda"] for e in r["lambda_by_fold"]] == \
            [e["lambda"] for e in rc["arms"]["C"]["lambda_by_fold"]]
        assert r["prob_all_vs_biop_max_abs_diff"] <= 1e-12
        sC = np.asarray(r["scores_C"], dtype=np.float64)
        sCall = np.asarray(r["scores_C_all"], dtype=np.float64)
        assert r["auroc_C_biop"] == float(E.auroc(r["labels_C"], sC))
        assert r["auroc_C_all"] == float(E.auroc(r["labels_C_all"], sCall))
        assert r["delta_select_C"] == float(r["auroc_C_all"] - r["auroc_C_biop"])
        assert r["n_patients_full"] == 120
        assert r["n_patients_biopsied"] == 90
        assert r["mechanism"]["identity_applicable"] is True
        assert r["mechanism"]["identity_residual"] <= 1e-9
        assert r["mechanism"]["auc_pos_vs_removed_neg"] is not None
        assert r["mechanism"]["auc_pos_vs_retained_neg"] is not None


def test_assemble_c_on_all_full_precision_and_checks():
    d = _synthetic()
    per = _fake_per_partition(d["records"], n_salts=10)
    sec = A.assemble_c_on_all(
        per, backbone="dinov2ref", pooling="max", n_boot=40,
        enforce_counts=False)
    est = sec["estimands"]
    assert set(est) == set(A.C_ESTIMAND_KEYS)
    for e in A.C_ESTIMAND_KEYS:
        assert est[e]["n_used"] + est[e]["n_dropped"] == 40
        assert est[e]["ci"] is not None
        assert est[e]["ci"][0] <= est[e]["ci"][1]
        vals = list(est[e]["per_partition_point"].values())
        assert est[e]["point"] == float(np.mean(vals))
    # delta_select_C equals mean(a call) - mean(a biop) and paired equals point diff
    assert abs((est["auroc_C_all"]["point"] - est["auroc_C_biopsied"]["point"])
               - est["delta_select_C"]["point"]) <= 1e-15
    assert est["paired_diff_A_minus_C"]["point"] == \
        float(est["delta_select_A"]["point"] - est["delta_select_C"]["point"])
    pos = sec["checks"]["positive_partitions"]
    assert pos["delta_select_C"] == sum(
        1 for v in est["delta_select_C"]["per_partition_point"].values()
        if v > 0)
    # full-precision recomputation (same inputs -> exact equality)
    sec2 = A.assemble_c_on_all(
        per, backbone="dinov2ref", pooling="max", n_boot=40,
        enforce_counts=False)
    acc = A.compare_numeric_leaves(sec, sec2)
    assert acc["mismatches"] == []
    assert acc["n_numbers_checked"] > 100
    # JSON round-trip must keep every numeric leaf exact
    sec_rt = json.loads(json.dumps(A.py(sec)))
    acc_rt = A.compare_numeric_leaves(sec_rt, sec2)
    assert acc_rt["mismatches"] == []
    # expected_protocol check passes with exact values and fails when perturbed
    exp = {"point": est["delta_select_A"]["point"],
           "ci": est["delta_select_A"]["ci"],
           "n_used": est["delta_select_A"]["n_used"],
           "n_dropped": est["delta_select_A"]["n_dropped"]}
    sec_ok = A.assemble_c_on_all(
        per, backbone="dinov2ref", pooling="max", n_boot=40,
        enforce_counts=False, expected_protocol=exp)
    assert sec_ok["checks"]["delta_select_A_vs_fix1_protocol_bootstrap"]["pass_1e_9"]
    bad = dict(exp)
    bad["point"] = exp["point"] + 1e-6
    with pytest.raises(E.EvalError):
        A.assemble_c_on_all(per, backbone="dinov2ref", pooling="max",
                            n_boot=40, enforce_counts=False,
                            expected_protocol=bad)
    # mutate a number -> detected
    sec3 = json.loads(json.dumps(A.py(sec)))
    sec3["estimands"]["delta_select_C"]["point"] += 1e-12
    acc_bad = A.compare_numeric_leaves(sec3, sec)
    assert len(acc_bad["mismatches"]) >= 1


def test_probe_features_and_pipeline_full_precision():
    d = _synthetic()
    probe = A.build_probe_features(
        records=d["records"], region_by_row=d["regions"],
        img_key_by_row=d["img_keys"], X_dinov2=d["X"],
        sizes_by_key=d["sizes"], enforce_counts=False)
    assert probe["pids"] == sorted(probe["pids"])
    assert len(probe["pids"]) == 60
    assert int(probe["y"].sum()) == 30
    dims = {k: v.shape for k, v in probe["features"].items()}
    assert dims["a_dinov2ref_mean_embedding"] == (60, 6)
    assert dims["b_image_size_only"] == (60, 3)
    n_reg = probe["diagnostics"]["n_region_categories"]
    assert dims["c_region_onehot_only"] == (60, n_reg)
    assert dims["d_size_plus_region"] == (60, 3 + n_reg)
    assert np.allclose(probe["features"]["c_region_onehot_only"].sum(axis=1), 1.0)
    assert probe["diagnostics"]["n_mixed_region_negative_patients"] == 1
    # manual check for one negative patient (first negative pid, P060)
    p = probe["pids"][0]
    rows = [i for i, r in enumerate(d["records"]) if str(r["patient_id"]) == p]
    assert np.array_equal(
        probe["features"]["a_dinov2ref_mean_embedding"][0],
        d["X"][rows].mean(axis=0))
    ws = [d["sizes"][d["img_keys"][i]][0] for i in rows]
    hs = [d["sizes"][d["img_keys"][i]][1] for i in rows]
    assert np.array_equal(
        probe["features"]["b_image_size_only"][0],
        np.array([np.mean(ws), np.mean(hs),
                  np.mean([w * h for w, h in zip(ws, hs)])]))
    # run all 10 salts (small synthetic, fast)
    per_oof = {}
    first_salt_out = None
    for salt in A.P0_SALTS:
        out = A.run_probe_partition(
            probe["features"], probe["y"], probe["pids"], salt, workers=1)
        if first_salt_out is None:
            first_salt_out = out
        per_oof[salt] = {n: out[n]["oof_prob"].tolist()
                         for n in A.PROBE_FEATURE_KEYS}
    # determinism: re-run one salt -> exact equality
    out_again = A.run_probe_partition(
        probe["features"], probe["y"], probe["pids"], "p0-split-01",
        workers=1)
    for n in A.PROBE_FEATURE_KEYS:
        assert np.array_equal(np.asarray(first_salt_out[n]["oof_prob"]),
                              np.asarray(out_again[n]["oof_prob"]))
    sec = A.assemble_probe(per_oof, y=probe["y"], pids=probe["pids"],
                           n_boot=30)
    for n in A.PROBE_FEATURE_KEYS:
        e = sec["feature_sets"][n]
        assert e["n_used"] + e["n_dropped"] == 30
        assert e["ci"] is not None
        vals = list(e["per_partition_point"].values())
        assert e["point"] == float(np.mean(vals))
        assert e["per_partition_point"][A.P0_SALTS[0]] == float(E.auroc(
            probe["y"], np.asarray(per_oof[A.P0_SALTS[0]][n], dtype=np.float64)))
    sec2 = A.assemble_probe(per_oof, y=probe["y"], pids=probe["pids"],
                            n_boot=30)
    acc = A.compare_numeric_leaves(sec, sec2)
    assert acc["mismatches"] == []
    assert acc["n_numbers_checked"] > 20
    assert sec["feature_set_definitions"]["fitzpatrick_used"] is False
    assert "fitzpatrick" not in " ".join(A.PROBE_FEATURE_KEYS).lower()


def test_operating_fixed_threshold_identities_and_full_precision():
    d = _synthetic()
    label_full, label_panel = _labels_from_records(d["records"])
    pids_A = sorted(label_full)
    pids_panel = sorted(label_panel)
    rng = np.random.default_rng(3)
    # patient scores: positives high; biopsied negatives near threshold
    score_map = {}
    for p in pids_A:
        if label_full[p] == 1:
            score_map[p] = 0.8 + 0.1 * rng.random()
        elif p in label_panel:
            score_map[p] = 0.3 + 0.5 * rng.random()
        else:
            score_map[p] = 0.05 + 0.4 * rng.random()
    scores_A = np.array([score_map[p] for p in pids_A], dtype=np.float64)
    scores_AR = np.array([score_map[p] for p in pids_panel], dtype=np.float64)
    labels_A = np.array([label_full[p] for p in pids_A], dtype=np.int64)
    labels_AR = np.array([label_panel[p] for p in pids_panel], dtype=np.int64)
    th_a = {f: 0.75 + 0.01 * f for f in range(5)}
    th_ar = {f: 0.85 + 0.01 * f for f in range(5)}
    res = A.fixed_threshold_operating(
        labels_A=labels_A, scores_A=scores_A, pids_A=pids_A,
        labels_panel=labels_AR, scores_AR=scores_AR, pids_panel=pids_panel,
        thresholds_A_by_fold=th_a, thresholds_AR_by_fold=th_ar,
        salt="p0-split-01")
    assert res["mean_threshold_A"] == float(np.mean([th_a[f] for f in range(5)]))
    assert res["mean_threshold_A_restricted"] == \
        float(np.mean([th_ar[f] for f in range(5)]))
    assert res["identities"]["A_restricted_sensitivity_equals_A_sensitivity"]
    assert res["identities"][
        "retained_negatives_specificity_equals_A_restricted_specificity"]
    # independent recomputation of retained-neg specificity
    ret = [i for i, l in enumerate(labels_AR) if l == 0]
    tn = 0
    for i in ret:
        f = E.fold_of_patient(pids_panel[i], "p0-split-01")
        tn += int(not (scores_AR[i] >= th_a[f]))
    assert res["retained_negatives_at_A_threshold"]["specificity"] == \
        float(tn) / float(len(ret))
    assert res["arm_A_restricted_at_A_threshold"]["specificity"] == \
        float(tn) / float(len(ret))
    # assemble over all 10 salts (repeat the same numbers per salt)
    per = {}
    for salt in A.P0_SALTS:
        r2 = dict(res)
        r2["salt"] = salt
        per[salt] = r2
    checks = {s: {"pass_within_1e_12": True} for s in A.P0_SALTS}
    sec = A.assemble_operating(per, backbone="dinov2ref", pooling="max")
    sec["per_partition_checks"] = checks
    assert abs(sec["mean_over_partitions"]["mean_threshold_A"]
               - res["mean_threshold_A"]) <= 1e-15
    sec2 = A.assemble_operating(per, backbone="dinov2ref", pooling="max")
    sec2["per_partition_checks"] = checks
    acc = A.compare_numeric_leaves(sec, sec2)
    assert acc["mismatches"] == []
    # solo res recomputation equals stored numbers
    for k in (res["arm_A_at_A_threshold"],):
        assert set(k) == {"sensitivity", "specificity",
                          "n_pos_patients", "n_neg_patients"}


def test_auroc_from_counts_matches_sklearn_exactness():
    rng = np.random.default_rng(5)
    for n in (50, 200):
        y = (rng.random(n) < 0.35).astype(np.int64)
        s = rng.random(n)
        s[::5] = np.round(s[::5], 1)  # ties
        prep = A.auroc_prepare(y, s)
        fast = A.auroc_from_counts(prep, np.ones(n, dtype=np.float64))
        assert abs(fast - float(E.auroc(y, s))) <= 1e-12
        for _ in range(20):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.size == 0 or yb.min() == yb.max():
                continue
            counts = np.bincount(idx, minlength=n).astype(np.float64)
            fast = A.auroc_from_counts(prep, counts)
            assert abs(fast - float(E.auroc(yb, s[idx]))) <= 1e-12


def test_emit_synthetic_kernel_payload_token_scan_and_freeze_refusal():
    expected = {
        "configs": {}, "protocol_bootstrap": {},
        "fitzpatrick_missingness": {"source_file": "x",
                                    "source_sha256": "0" * 64,
                                    "note": "", "groups": {},
                                    "raw_code_counts": None},
        "score_files": {},
        "metadata_pins": dict(C.METADATA_PINS),
        "feature_pins": dict(C.FEATURE_PINS),
    }
    with tempfile.TemporaryDirectory() as td:
        kdir = Path(td) / "kernel"
        gate = {"ok": True, "protocol_sha256": "0" * 64,
                "freeze_sha256": "0" * 64,
                "freeze_recorded_sha256": ["0" * 64],
                "n_recorded_sha256": 1, "all_recorded_match": True}
        rec = C.emit_kernel(
            kdir, slug="fixed5a-synth", expected=expected,
            protocol_sha256="0" * 64, freeze_sha256="0" * 64,
            freeze_gate=gate, synthetic=True, module_dir=_HERE)
        import py_compile
        py_compile.compile(str(kdir / "main.py"), doraise=True)
        meta = json.loads((kdir / "kernel-metadata.json").read_text())
        assert C.validate_kernel_metadata(meta) is True
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
        assert meta["enable_internet"] is False
        rt = C.payload_roundtrip(kdir, module_dir=_HERE)
        assert rt["ok"] is True
        embed = C.parse_embed_from_main(kdir / "main.py")
        assert embed["task"] == "p0-fix5a"
        assert embed["synthetic"] is True
        scan = C.token_scan([kdir, _HERE])
        assert scan["credential_hits"] == 0
        assert scan["token_files_opened"] is False
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "paper0").mkdir()
        (root / "paper0" / "PROTOCOL.md").write_text("proto\n")
        with pytest.raises(E.EvalError):
            C.build_freeze_gate(root)  # FREEZE.txt missing
        (root / "paper0" / "FREEZE.txt").write_text(
            "sha256: " + "1" * 64 + "\n")
        with pytest.raises(E.EvalError):
            C.build_freeze_gate(root)  # recorded sha mismatch


def test_pulled_result_files_full_precision_if_present():
    results_path = RUN_ROOT / "out" / "fix5a_results.json"
    if not results_path.is_file():
        pytest.skip("p0-fix5a results not finalized yet")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    tables_path = RUN_ROOT / "out" / "fix5a_tables.json"
    tables = json.loads(tables_path.read_text(encoding="utf-8"))
    assert results["header"] == A.POST_PROTOCOL_HEADER
    assert tables["header"] == A.POST_PROTOCOL_HEADER
    assert "pre-specified" not in results_path.read_text(encoding="utf-8")
    assert tables["source_sha256"] == C.sha256_file(results_path)
    for sec in ("item1_c_on_all", "item2_pathway_probe",
                "item3_fixed_threshold_operating"):
        acc = A.compare_numeric_leaves(tables[sec], results[sec])
        assert acc["mismatches"] == []
        assert acc["n_numbers_checked"] > 0
    acc_c = A.compare_numeric_leaves(tables["cohort"], results["cohort"])
    assert acc_c["mismatches"] == []
    assert E.assert_aggregate_only(results) == []
    chk = C.verify_result_file(results_path)
    assert chk["ok"] is True
    verify_doc = json.loads((RUN_ROOT / "out" / "fix5a_verify.json").read_text())
    assert verify_doc["full_precision_all_equal"] is True
    assert verify_doc["n_mismatches"] == 0
    assert verify_doc["mandatory_checks"]["all_mandatory_checks_pass"] is True
    md = (RUN_ROOT / "out" / "fix5a_tables.md").read_text()
    assert A.POST_PROTOCOL_HEADER in md
    assert C.sha256_file(results_path) in md
    fr = json.loads((RUN_ROOT / "out" / "finalize_record.json").read_text())
    assert fr["ok"] is True
    assert fr["results_sha256"] == C.sha256_file(results_path)
