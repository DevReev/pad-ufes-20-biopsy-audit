#!/usr/bin/env python3
"""Synthetic tests for p0-fix2 relabel script."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    path = Path(__file__).with_name("f2_recheck_relabel.py")
    spec = importlib.util.spec_from_file_location("f2_relabel_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_module()


def _row(item, engine, recheck, abs_diff=None, tol=1e-6, passed=True, extra=None):
    return {"item": item, "scope": "scope", "engine": engine, "recheck": recheck,
            "abs_diff": abs_diff, "tolerance": tol, "pass": passed,
            "extra": extra}


def test_classify_statuses():
    # exact zero -> PASS
    st, ad, _ = M.classify(_row("a", 0.1, 0.1, 0.0))
    assert st == M.STATUS_PASS and ad == 0.0
    # 1-2 ulp, old exact-equality FAIL -> agree (float precision), not FAIL
    st, ad, _ = M.classify(_row("ci", 0.07444334427427017, 0.07444334427427018,
                                1.3877787807814457e-17, tol="exact", passed=False))
    assert st == M.STATUS_AGREE_FP and ad > 0
    st, ad, _ = M.classify(_row("ci", 0.13353758110712022, 0.1335375811071202,
                                2.7755575615628914e-17, tol="exact", passed=False))
    assert st == M.STATUS_AGREE_FP
    # within 1e-6 but larger than float precision -> PASS
    st, ad, _ = M.classify(_row("tol", 0.1, 0.1 + 5e-7, 5e-7, tol=1e-6))
    assert st == M.STATUS_PASS
    # beyond 1e-6 -> FAIL
    st, ad, _ = M.classify(_row("bad", 0.1, 0.1 + 2e-6, 2e-6, tol=1e-6))
    assert st == M.STATUS_FAIL
    # boundary: exactly 1e-6 is within tolerance (passes)
    st, ad, _ = M.classify(_row("edge", 0.1, 0.1 + 1e-6, 1e-6, tol=1e-6))
    assert st == M.STATUS_PASS


def test_abs_diff_for_non_numeric_rows():
    # extra.max_abs_diff used when stored abs_diff is None
    r = _row("mechanism_auc_pos_vs_removed_max_abs_diff",
             "per-config engine values", 1.11e-16, None, tol=None,
             extra={"max_abs_diff": 1.11e-16, "tolerance": 1e-6})
    st, ad, note = M.classify(r)
    assert ad == 1.11e-16 and note == "max_abs_diff"
    assert st == M.STATUS_AGREE_FP
    # extra.abs_diff_mean for three_backbone_signs
    r2 = _row("three_backbone_signs", {"a": 1}, {"a": 1}, None, tol=1e-6,
              extra={"abs_diff_mean": 4.16e-17})
    st2, ad2, note2 = M.classify(r2)
    assert ad2 == 4.16e-17 and note2 == "abs_diff_mean"
    assert st2 == M.STATUS_AGREE_FP
    # exact equal dict -> abs diff 0, PASS
    r3 = _row("primary_10_partition_sign_count",
              {"positive": 10, "negative": 0, "zero": 0},
              {"positive": 10, "negative": 0, "zero": 0},
              None, tol="exact")
    st3, ad3, _ = M.classify(r3)
    assert ad3 == 0.0 and st3 == M.STATUS_PASS
    # exact count rows with pass and no mismatches -> 0, PASS
    r4 = _row("mechanism_counts_exact", "all_equal", True, None, tol=None,
              extra={"counts_match_all": True})
    st4, ad4, _ = M.classify(r4)
    assert ad4 == 0.0 and st4 == M.STATUS_PASS
    # non-numeric failed row without numeric diff -> FAIL
    r5 = _row("weird", "a", "b", None, tol="exact", passed=False)
    st5, ad5, _ = M.classify(r5)
    assert st5 == M.STATUS_FAIL and ad5 is None


def test_relabel_summary_and_md():
    comparison = {
        "task": "p0-fix1-t9",
        "required_items": [
            _row("primary_mean_delta_select", 0.1, 0.1, 0.0),
            _row("primary_ci_lower", 0.074, 0.07400000000000001, 1.38e-17,
                 tol="exact", passed=False),
            _row("primary_ci_upper", 0.133, 0.13300000000000002, 2.77e-17,
                 tol="exact", passed=False),
            _row("mechanism_auc_pos_vs_removed_max_abs_diff",
                 "per-config engine values", 1.11e-16, None, tol=None,
                 extra={"max_abs_diff": 1.11e-16}),
        ],
        "optional_items": [
            _row("primary_delta_images_mean", 0.01, 0.01 + 5e-17, 5e-17,
                 tol="exact", passed=False),
        ],
        "supplementary_items": [
            _row("diagnostic_trapezoid_ci_lower", 0.07, 0.07, 0.0),
        ],
    }
    src = {
        "comparison_json": {"path": "x", "sha256": "a" * 64, "bytes": 1},
        "comparison_table_md": {"path": "y", "sha256": "b" * 64, "bytes": 1},
        "verify_record": {"path": "z", "sha256": "c" * 64},
        "vm_result_sha256": "d" * 64,
        "fix1_t9_task": "p0-fix1-t9",
    }
    res = M.relabel(comparison, src)
    s = res["summary"]
    assert s["required"]["n_items"] == 4
    assert s["required"]["n_fail"] == 0
    assert s["required"]["all_within_1e_6"] is True
    assert s["required"]["n_agree_float_precision"] == 3
    assert s["required"]["n_pass_exact_or_within_tol"] == 1
    assert s["optional"]["all_within_1e_6"] is True
    assert s["supplementary"]["all_within_1e_6"] is True
    md = res["markdown"]
    assert "agree (float precision)" in md
    assert "**Required items within 1e-6: PASS**" in md
    assert "FAIL" in md  # label appears in header/row column but not as a status
    for r in res["rows"]:
        assert r["relabelled_status"] != M.STATUS_FAIL
