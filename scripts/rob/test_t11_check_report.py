#!/usr/bin/env python3
"""Synthetic-fixture tests for scripts/paper0/rob/t11_check_report.py.

No real data, labels, features, tokens or network are used.  The fixture
builds a miniature directory tree with the same aggregate-JSON shapes as the
real p0-rob-t1..t10 outputs.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t11_check_report as t11  # noqa: E402


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _wj(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")),
                    encoding="utf-8")
    return path


def _wtext(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _hex40(tag):
    return hashlib.sha256(tag.encode()).hexdigest()[:40]


def _hex64(tag):
    return hashlib.sha256(tag.encode()).hexdigest()


def _arms_for(bb, salt, pool, b_idx, s_idx, p_idx):
    dsel = 0.10 + 0.001 * b_idx + 0.002 * s_idx + 0.0005 * p_idx
    aA = 0.90 - 0.002 * b_idx + 0.0001 * s_idx
    aR = aA - dsel
    dimg = -0.004 + 0.0001 * s_idx - 0.0003 * b_idx
    aB = aR - dimg
    dtr = 0.010 - 0.001 * b_idx + 0.0002 * p_idx
    aC = aB - dtr
    prev_A = 643.0 / 1373.0
    prev_R = 643.0 / 783.0
    val = {"A": aA, "B": aB, "C": aC, "A_restricted": aR}
    arms = {}
    for arm in t11.ARMS:
        cnt = t11.EXPECTED_ARMS[arm]
        prev = prev_A if arm == "A" else prev_R
        arms[arm] = {
            "auroc": val[arm],
            "ci": [val[arm] - 0.02, val[arm] + 0.02],
            "auprc": 0.88 + 0.01 * b_idx,
            "prevalence": prev,
            "auprc_prevalence_baseline": prev,
            "sensitivity_at_spec_0_90": {
                "sensitivity": 0.99,
                "achieved_specificity": 0.10 + 0.01 * p_idx,
            },
            "calibration": {"slope": 1.0 + 0.01 * b_idx,
                            "intercept": -0.1},
            "n_valid_boot": 2000,
            "edge_lambda_warnings": 0,
            "n_patients": cnt["n_patients"],
            "n_positive_patients": cnt["n_positive_patients"],
            "n_negative_patients": cnt["n_negative_patients"],
            "n_images": cnt["n_images"],
            "uses_A_fitted_models": arm in ("B", "A_restricted"),
        }
    system = {
        "auroc_A": aA, "auroc_B": aB, "auroc_C": aC,
        "auroc_A_restricted": aR, "delta_select": dsel,
    }
    return dsel, dimg, dtr, arms, system


def make_fixture(root):
    root = Path(root)
    proto_text = (
        "# Synthetic protocol\n"
        "Patient bootstrap: 5,000 draws, seed 20261220.\n"
        "Duplicate sensitivity analyses: group-aware folds and duplicate-collapsed.\n"
    )
    proto_path = _wtext(root / t11.PROTOCOL_REL, proto_text)
    proto_sha = _sha_file(proto_path)
    freeze_text = ("protocol: paper0/PROTOCOL.md\nversion: 1.0\n"
                   "sha256: %s\nfrozen_utc: 2026-12-20T00:00:00Z\n" % proto_sha)
    freeze_path = _wtext(root / t11.FREEZE_REL, freeze_text)
    freeze_file_sha = _sha_file(freeze_path)

    for i in range(1, 11):
        _wtext(root / ("runs/reports/p0-rob-t%d.md" % i), (
            "# p0-rob-t%d fixture report\n\n"
            "**Banner: %s**\n**Stamp: %s**\n"
            "Outcome: PASS\n\n"
            "## 3. Acceptance check\n\n"
            "| item | observed | verdict |\n|---|---|---|\n"
            "| pytest on synthetic fixtures | fixture tests passed | PASS |\n"
            "| end-to-end behaviour check | fixture observed value | PASS |\n"
        ) % (i, t11.BANNER, t11.STAMP))
    for i in range(1, 12):
        _wtext(root / ("runs/tasks/p0-rob-t%d.md" % i),
               "# p0-rob-t%d synthetic task file\n" % i)

    meta_sha = t11.EXPECTED_METADATA_SHA256
    meta_bytes = t11.EXPECTED_METADATA_BYTES
    feat_sha = {
        "clip": _hex64("fixture clip features"),
        "convnext": _hex64("fixture convnext features"),
        "dinov2": _hex64("fixture dinov2 features"),
    }
    rev = {
        "clip": _hex40("fixture clip revision"),
        "convnext": _hex40("fixture convnext revision"),
        "dinov2": _hex40("fixture dinov2 revision"),
    }
    weight = {
        "clip": _hex64("fixture clip weights"),
        "convnext": _hex64("fixture convnext weights"),
        "dinov2": _hex64("fixture dinov2 weights"),
    }
    feat_bytes = {"clip": 7070290, "convnext": 9423586, "dinov2": 13274198}

    m1 = {
        "task": "p0-rob-t1", "banner": t11.BANNER, "stamp": t11.STAMP,
        "labels_read": False, "n_images": 2298, "n_done": 2298, "n_failed": 0,
        "metadata_sha256": meta_sha, "metadata_bytes": meta_bytes,
        "dim": 768, "embed_shape": [2298, 768],
        "model_id": "openai/clip-vit-base-patch16", "model_licence": "MIT",
        "hf_revision": rev["clip"], "weight_sha256": weight["clip"],
        "preprocessing": {"source": "fixture"},
        "feature_file": {"name": "features_clip.npz", "bytes": feat_bytes["clip"],
                         "sha256": feat_sha["clip"]},
        "wall_cap_s": 1080.0,
        "timing": {"elapsed_s": 422.715, "wall_cap_s": 1080.0,
                   "wall_over_cap": False,
                   "started_utc": "2026-12-20T14:19:17Z",
                   "finished_utc": "2026-12-20T14:26:20Z"},
    }
    m2 = {
        "task": "p0-rob-t2", "banner": t11.BANNER, "stamp": t11.STAMP,
        "labels_read": False, "n_images": 2298, "n_done": 2298, "n_failed": 0,
        "metadata_sha256": meta_sha, "metadata_bytes": meta_bytes,
        "dim": 1024, "embed_shape": [2298, 1024],
        "model_id": "timm/convnext_base.fb_in22k_ft_in1k",
        "model_licence": "apache-2.0",
        "hf_revision": rev["convnext"], "weight_sha256": weight["convnext"],
        "preprocessing": {"source": "fixture"},
        "feature_file": {"name": "features_convnext.npz",
                         "bytes": feat_bytes["convnext"],
                         "sha256": feat_sha["convnext"]},
        "timing": {"cap_s": 1080.0, "within_cap": True,
                   "session_start_utc": "2026-12-20T14:22:21Z"},
    }
    m3 = {
        "task": "p0-rob-t3", "banner": t11.BANNER, "stamp": t11.STAMP,
        "usable_as_is": True, "status": "OK",
        "metadata_sha256": meta_sha, "metadata_bytes": meta_bytes,
        "model": "dinov2_vitb14", "licence": "Apache-2.0",
        "repo": "facebookresearch/dinov2",
        "revision": rev["dinov2"], "weights_sha256": weight["dinov2"],
        "checkpoint_sha256": feat_sha["dinov2"],
        "checkpoint_bytes": feat_bytes["dinov2"],
        "clean_embed_shape": [2298, 768], "n_done": 2298,
        "n_degraded": 1166, "n_images": 2298, "n_patients": 1373,
        "checks": {"all": True}, "elapsed_s": 1.41,
        "wall_cap_s": 108.0, "wall_over_cap": False,
    }
    _wj(root / t11.T1_MANIFEST, m1)
    _wj(root / t11.T2_MANIFEST, m2)
    _wj(root / t11.T3_MANIFEST, m3)

    # Grid configs + manifests
    primary = None
    all_grid_rels = []
    for b_idx, bb in enumerate(t11.BACKBONES):
        shard = t11.SHARD[bb]
        task = "p0-" + shard
        dim = t11.EXPECTED_DIM[bb]
        cids = []
        configs = {}
        for s_idx, salt in enumerate(t11.SALTS):
            for p_idx, pool in enumerate(t11.POOLINGS):
                dsel, dimg, dtr, arms, system = _arms_for(
                    bb, salt, pool, b_idx, s_idx, p_idx)
                cid = t11.config_id(bb, salt, pool)
                cfg = {
                    "alpha": 0.05, "n_boot": 2000, "seed": 0,
                    "task": task, "banner": t11.BANNER, "stamp": t11.STAMP,
                    "status": "OK", "backbone": bb, "salt": salt,
                    "pooling": pool, "config_id": cid,
                    "feature_dim": dim, "features_sha256": feat_sha[bb],
                    "metadata_sha256": meta_sha,
                    "protocol_sha256": proto_sha, "freeze_sha256": proto_sha,
                    "elapsed_s": 1.0 + 0.01 * len(all_grid_rels),
                    "arm_counts": {a: dict(t11.EXPECTED_ARMS[a]) for a in t11.ARMS},
                    "arms": arms,
                    "primary_delta_select": {
                        "point": dsel,
                        "ci": [dsel - 0.02, dsel + 0.02],
                        "n_valid_boot": 2000,
                    },
                    "secondary_deltas": {
                        "delta_images": {"point": dimg,
                                         "ci": [dimg - 0.01, dimg + 0.01],
                                         "n_valid_boot": 2000},
                        "delta_train": {"point": dtr,
                                        "ci": [dtr - 0.01, dtr + 0.01],
                                        "n_valid_boot": 2000},
                        "decomposition": {
                            "A_minus_B": system["auroc_A"] - system["auroc_B"],
                            "abs_error": 0.0,
                            "delta_select_plus_delta_images": dsel + dimg,
                            "tolerance": 1e-12,
                            "within_tolerance": True,
                        },
                    },
                }
                rel = t11.grid_config_rel(bb, salt, pool)
                _wj(root / rel, cfg)
                all_grid_rels.append(rel)
                cids.append(cid)
                configs[cid] = (rel, cfg, system)
                if cid == "dinov2__b3-fold__max":
                    primary = cfg
        config_entries = []
        final_shas = {}
        elapsed = 0.0
        for cid in cids:
            rel, cfg, system = configs[cid]
            fsha = _sha_file(root / rel)
            final_shas[cid] = fsha
            elapsed += float(cfg["elapsed_s"])
            config_entries.append({
                "config_id": cid, "status": "OK",
                "delta_select": cfg["primary_delta_select"]["point"],
                "auroc_A": cfg["arms"]["A"]["auroc"],
                "auroc_B": cfg["arms"]["B"]["auroc"],
                "auroc_C": cfg["arms"]["C"]["auroc"],
                "auroc_A_restricted": cfg["arms"]["A_restricted"]["auroc"],
                "json_sha256": fsha,
            })
        wall_cap = {"dinov2": 2160.0, "clip": 2160.0, "convnext": 2400.0}[bb]
        manifest = {
            "task": task, "backbone": bb, "banner": t11.BANNER,
            "stamp": t11.STAMP, "n_configs": 22, "all_complete": True,
            "completed": cids, "failed": [], "not_run_deadline": [],
            "wall_over_cap": False, "n_boot": 2000, "seed": 0, "alpha": 0.05,
            "features_sha256": feat_sha[bb], "metadata_sha256": meta_sha,
            "protocol_sha256": proto_sha, "freeze_sha256": proto_sha,
            "freeze_verified": True, "dim": dim, "elapsed_s": elapsed,
            "wall_cap_s": wall_cap, "kernel_slug": "fixture-kernel",
            "kernel_version": 1, "configs": config_entries,
            "final_json_sha256": final_shas,
        }
        _wj(root / t11.grid_manifest_rel(bb), manifest)

    # Audit t7 from primary config
    audit7 = {
        "task": "p0-audit-t7", "banner": t11.BANNER, "stamp": t11.STAMP,
        "arms": {a: {"auroc": primary["arms"][a]["auroc"]}
                 for a in t11.ARMS},
        "arm_counts": {a: dict(t11.EXPECTED_ARMS[a]) for a in t11.ARMS},
        "data": {"n_patients": 1373, "n_images": 2298},
    }
    _wj(root / t11.AUDIT_T7, audit7)
    audit7_sha = _sha_file(root / t11.AUDIT_T7)
    ref5 = {
        "task": "p0-rob-t5", "banner": t11.BANNER, "stamp": t11.STAMP,
        "ok": True, "config_id": "dinov2__b3-fold__max",
        "reference_t7_path": t11.AUDIT_T7,
        "t7_reference_sha256": audit7_sha, "tolerance": 0.001,
        "arm_counts_exact": True, "auroc_within_tolerance": True,
        "differences": [],
    }
    _wj(root / t11.T5_REFERENCE_CHECK, ref5)

    # Audit t2 (minimal) and audit t4
    _wj(root / t11.AUDIT_T2, {"task": "p0-audit-t2", "banner": t11.BANNER,
                              "stamp": t11.STAMP})
    audit2_sha = _sha_file(root / t11.AUDIT_T2)
    audit4 = {
        "task": "p0-audit-t4", "banner": t11.BANNER, "stamp": t11.STAMP,
        "exact": {"n_groups": 15, "n_images_in_groups": 30, "n_pairs": 15,
                  "n_groups_crossing_patients": 0,
                  "n_groups_crossing_outer_folds": 0},
        "near": {"n_groups": 26, "n_images_in_groups": 68, "n_pairs": 54,
                 "n_groups_crossing_patients": 8,
                 "n_groups_crossing_outer_folds": 8},
        "exact_duplicate_image_digest": _hex64("fixture exact digest"),
        "phash_image_digest": _hex64("fixture phash digest"),
        "metadata_bytes": meta_bytes, "metadata_sha256": meta_sha,
        "n_images": 2298, "n_metadata_rows": 2298, "n_images_unjoined": 0,
        "n_duplicate_image_keys": 0, "n_image_keys_unique": 2298,
        "n_metadata_without_image": 0,
    }
    _wj(root / t11.AUDIT_T4, audit4)
    audit4_sha = _sha_file(root / t11.AUDIT_T4)

    obs_keys = ["exact", "near", "exact_duplicate_image_digest",
                "phash_image_digest", "metadata_bytes", "metadata_sha256",
                "n_images", "n_metadata_rows", "n_images_unjoined",
                "n_duplicate_image_keys", "n_image_keys_unique",
                "n_metadata_without_image"]
    self_snapshot = {k: json.loads(json.dumps(audit4[k])) for k in obs_keys}
    collapsed_arm_counts = {
        "A": {"n_patients": 1364, "n_positive_patients": 643,
              "n_negative_patients": 721, "n_images": 2256},
        "B": {"n_patients": 781, "n_positive_patients": 643,
              "n_negative_patients": 138, "n_images": 1317},
        "C": {"n_patients": 781, "n_positive_patients": 643,
              "n_negative_patients": 138, "n_images": 1317},
        "A_restricted": {"n_patients": 781, "n_positive_patients": 643,
                         "n_negative_patients": 138, "n_images": 1451},
    }
    r9 = {
        "task": "p0-rob-t9", "banner": t11.BANNER, "stamp": t11.STAMP,
        "status": "OK", "seed": 0, "n_boot": 2000, "alpha": 0.05,
        "wall_over_cap": False, "private_scores_written": True,
        "elapsed_s": 815.87, "wall_cap_s": 900.0,
        "protocol_sha256": proto_sha, "freeze_sha256": freeze_file_sha,
        "metadata_sha256": meta_sha, "features_sha256": feat_sha["dinov2"],
        "freeze_gate": {"ok": True, "protocol_sha256": proto_sha,
                        "freeze_sha256": freeze_file_sha,
                        "n_recorded_sha256": 1},
        "checks": {"aggregate_only": True, "status_ok": True,
                   "t4_self_check_all_true": True,
                   "t4_self_check_present": True},
        "t4_self_check": {
            "checked": True, "match": True, "all_true": True,
            "n_mismatches": 0, "mismatches": [],
            "checks": {"digests_match": True, "exact_match": True,
                       "join_counts_match": True, "match": True,
                       "metadata_match": True, "near_match": True},
            "expected_source": t11.AUDIT_T4,
            "expected_result_sha256": audit4_sha,
            "observed": self_snapshot, "expected": self_snapshot,
        },
        "collapsed": {
            "n_images_before": 2298, "n_images_after": 2256,
            "n_images_dropped": 42, "n_patients_before": 1373,
            "n_patients_after": 1364, "n_patients_dropped": 9,
            "dropped_by_family": {"both": 7, "exact_only": 14,
                                  "near_only": 21},
            "all_dropped_accounted": True, "biopsied_mask_unchanged": True,
            "n_collapse_groups": 26, "n_images_in_collapse_groups": 68,
            "n_patient_label_changes_vs_original_cohort": 0,
            "n_positive_patients_before": 643,
            "n_positive_patients_after": 643,
        },
        "arm_counts": collapsed_arm_counts,
        "arm_recount": collapsed_arm_counts,
        "arm_recount_match": True, "engine_counts_match": True,
        "engine_result": {"arm_counts": collapsed_arm_counts},
        "primary_delta_select": {
            "point": 0.112446, "ci": [0.083284, 0.144957],
            "n_valid_boot": 2000},
    }
    _wj(root / t11.T9_RESULT, r9)

    r8 = {
        "task": "p0-rob-t8", "banner": t11.BANNER, "stamp": t11.STAMP,
        "status": "OK", "images_opened": 0, "pixels_read": 0,
        "elapsed_s": 0.62, "wall_cap_s": 360.0, "wall_over_cap": False,
        "protocol_sha256": proto_sha, "freeze_sha256": freeze_file_sha,
        "metadata_sha256": meta_sha,
        "freeze_gate": {"ok": True, "protocol_sha256": proto_sha,
                        "freeze_sha256": freeze_file_sha,
                        "n_recorded_sha256": 1},
        "kept_plus_removed_equals_n_negative": True,
        "verification": {"counts_match": True, "table_problems": [],
                         "kept_plus_removed_equals_730": True},
        "cohort": {
            "n_images": 2298, "n_patients": 1373,
            "n_positive_patients": 643, "n_negative_patients": 730,
            "n_biopsied_images": 1342, "n_biopsied_patients": 783,
            "n_biopsied_positive_patients": 643,
            "n_biopsied_negative_patients": 140,
            "n_non_biopsied_images": 956,
            "n_kept_negative_patients": 140,
            "n_removed_negative_patients": 590,
            "n_kept_positive_patients": 643,
            "n_negative_kept_plus_removed": 730,
        },
        "tables_present": ["diagnosis_mix", "age_band", "fitzpatrick",
                           "region", "images_per_patient",
                           "image_size_device"],
        "tables": {
            "diagnosis_mix": {"image_level": {"groups": {
                grp: {"all": {"denominator": den,
                              "by_class": {cls: {"n": n, "pct": 1.0}
                                           for cls, n in pairs.items()}}}
                for grp, den, pairs in [
                    ("kept", 220, {"ACK": 146, "NEV": 57, "SEK": 17}),
                    ("removed", 820, {"ACK": 456, "NEV": 173, "SEK": 191}),
                    ("all_negatives", 1040, {"ACK": 602, "NEV": 230,
                                             "SEK": 208}),
                ]}}},
            "fitzpatrick": {"groups": {
                grp: {"by_category": {"unknown": {"n": n, "pct": 100.0}}}
                for grp, n in [("kept", 140), ("removed", 590),
                               ("all_negatives", 730)]}},
            "age_band": {"groups": {
                grp: {"by_band": {"inconsistent": {"n": inc, "pct": 1.0},
                                  "missing/invalid": {"n": 0, "pct": 0.0}}}
                for grp, inc in [("kept", 8), ("removed", 16),
                                 ("all_negatives", 24)]}},
            "images_per_patient": {"groups": {
                grp: {"mean": m, "median": 1.0, "min": 1, "max": mx}
                for grp, m, mx in [("kept", 1.5714, 5),
                                   ("removed", 1.3898, 7),
                                   ("all_negatives", 1.4247, 7)]}},
            "image_size_device": {"present": False,
                                  "n_metadata_columns": 26,
                                  "matched_columns": []},
        },
    }
    _wj(root / t11.T8_RESULT, r8)

    # Figure files + manifest
    figure_bytes = {}
    for rel in t11.FIGURE_FILES:
        if rel.endswith(".pdf"):
            data = b"%PDF-1.4\n% fixture vector pdf\n"
        else:
            data = b"\x89PNG\r\n\x1a\nfixture png placeholder\n"
        _wtext_bytes(root / rel, data)
        figure_bytes[rel] = (len(data), _sha_bytes(data))
    fm_inputs = []
    for rel in all_grid_rels:
        p = root / rel
        fm_inputs.append({"path": rel, "bytes": p.stat().st_size,
                          "sha256": _sha_file(p), "role": "config_result",
                          "verified": True})
    for rel, role in [(t11.T8_RESULT, "result"), (t11.T9_RESULT, "result"),
                      (t11.AUDIT_T2, "cohort_counts"),
                      (t11.AUDIT_T4, "duplicate_counts")]:
        p = root / rel
        fm_inputs.append({"path": rel, "bytes": p.stat().st_size,
                          "sha256": _sha_file(p), "role": role,
                          "verified": True})
    outputs = {}
    for key, stem in (("fig1", "fig1_patient_flow"),
                      ("fig2", "fig2_auroc_by_arm"),
                      ("fig3", "fig3_delta_select_splits_backbones")):
        files = {}
        for kind in ("pdf", "png"):
            rel = "runs/paper0/rob-t10/figures/%s.%s" % (stem, kind)
            files[kind] = {"path": rel, "bytes": figure_bytes[rel][0],
                           "sha256": figure_bytes[rel][1]}
        outputs[key] = {"stem": stem, "files": files}
    fm = {
        "banner": t11.BANNER, "stamp": t11.STAMP, "task": "p0-rob-t10",
        "inputs": fm_inputs, "n_input_files": len(fm_inputs),
        "outputs": outputs,
        "pins": {"t2_sha256": audit2_sha, "t4_sha256": audit4_sha},
        "checks": {
            "aggregate_only": True, "all_inputs_sha256_verified": True,
            "all_plots_read_from_json": True, "banner_stamp_embedded": True,
            "no_hardcoded_numbers": True,
            "expected_inputs": {"audit_t2": 1, "audit_t4": 1,
                                "config_results": 66, "rob_t8": 1,
                                "rob_t9": 1},
            "n_trace_values": {"fig1": 25, "fig2": 36, "fig3": 99},
        },
    }
    _wj(root / t11.FIGURES_MANIFEST, fm)

    for i in range(1, 11):
        _wj(root / ("runs/paper0/rob-t%d/token_scan.json" % i), {
            "banner": t11.BANNER, "stamp": t11.STAMP,
            "task": "p0-rob-t%d" % i, "files_scanned": 10 + i,
            "token_files_opened": False, "credential_hits": 0, "hits": [],
        })
    return root


def _wtext_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_all_checks_true_on_synthetic_fixture(tmp_path):
    root = make_fixture(tmp_path)
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=True, check_colab=False)
    bad = [k for k, v in res["checks"].items() if not v]
    assert bad == [], "failed checks: %s" % bad
    assert res["ok"] is True
    assert res["n_failed_checks"] == 0
    # every boolean in check.json's checks map is true
    obj = json.loads((root / t11.RUN_DIR_REL / "check.json").read_text())
    assert obj["checks"] and all(v is True for v in obj["checks"].values())
    assert isinstance(obj["n_checks"], int) and obj["n_failed_checks"] == 0
    report = (root / t11.REPORT_REL).read_text()
    assert t11.BANNER in report and t11.STAMP in report
    for sec in t11.REQUIRED_SECTIONS:
        assert sec in report


def test_missing_report_detected(tmp_path):
    root = make_fixture(tmp_path)
    # no consolidated report exists yet -> checker must report it missing
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=False, check_colab=False)
    assert res["checks"]["report_exists"] is False
    assert res["ok"] is False
    assert res["n_failed_checks"] > 1


def test_missing_ticket_report_detected(tmp_path):
    root = make_fixture(tmp_path)
    (root / "runs/reports/p0-rob-t3.md").unlink()
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=True, check_colab=False)
    assert res["checks"]["ticket_reports_present_10_of_10"] is False
    assert res["checks"]["all_required_inputs_exist"] is False
    assert res["ok"] is False


def test_number_mismatch_detected(tmp_path):
    root = make_fixture(tmp_path)
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=True, check_colab=False)
    assert res["ok"] is True
    ctx = t11.build_context(root)
    claim_rows = t11.render_headline_claim_lines(t11.headline_claim_rows(ctx))
    assert claim_rows
    # Take a headline row's numeric value and replace it with a wrong value.
    row = claim_rows[0]
    cells = row.split("|")
    value = cells[2].strip()
    wrong = "0.999999" if value != "0.999999" else "0.111111"
    rp = root / t11.REPORT_REL
    text = rp.read_text()
    mutated = text.replace("| %s |" % value, "| %s |" % wrong, 1)
    assert mutated != text
    rp.write_text(mutated, encoding="utf-8")
    res2 = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                   build=False, check_colab=False)
    assert res2["ok"] is False
    assert res2["checks"]["headline_numbers_match_json"] is False


def test_grid_row_number_mismatch_detected(tmp_path):
    root = make_fixture(tmp_path)
    t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
            build=True, check_colab=False)
    ctx = t11.build_context(root)
    seen, pre = t11.grid_table_rows(ctx)
    assert len(seen) == 6 and len(pre) == 60
    row = seen[0]
    cells = row.split("|")
    # mutate the first AUROC cell of the primary row
    value = cells[2].strip()
    wrong = "0.123456" if value != "0.123456" else "0.654321"
    rp = root / t11.REPORT_REL
    text = rp.read_text()
    mutated = text.replace(row, row.replace(value, wrong, 1), 1)
    assert mutated != text
    rp.write_text(mutated, encoding="utf-8")
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=False, check_colab=False)
    assert res["checks"]["grid_table_66_rows_match_json"] is False
    assert res["ok"] is False


def test_forbidden_id_detected(tmp_path):
    root = make_fixture(tmp_path)
    t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
            build=True, check_colab=False)
    rp = root / t11.REPORT_REL
    rp.write_text(rp.read_text() + "\nleaked per-unit field: patient_id\n",
                  encoding="utf-8")
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=False, check_colab=False)
    assert res["checks"]["no_forbidden_per_unit_substrings"] is False
    assert res["ok"] is False


def test_banned_wording_detected(tmp_path):
    root = make_fixture(tmp_path)
    t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
            build=True, check_colab=False)
    rp = root / t11.REPORT_REL
    rp.write_text(rp.read_text() + "\nThis is a novel result.\n",
                  encoding="utf-8")
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=False, check_colab=False)
    assert res["checks"]["no_banned_wording"] is False
    assert res["ok"] is False


def test_aggregate_only_guard_detects_forbidden_key(tmp_path):
    root = make_fixture(tmp_path)
    rel = t11.grid_config_rel("dinov2", "p0-split-01", "max")
    p = root / rel
    obj = json.loads(p.read_text())
    obj["patient_id"] = "x"
    p.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
    res = t11.run(root, t11.REPORT_REL, t11.RUN_DIR_REL,
                  build=True, check_colab=False)
    assert res["checks"]["grid_configs_aggregate_only"] is False
    assert res["ok"] is False


def test_token_scan_clean_and_fake_token(tmp_path):
    root = tmp_path
    scripts = root / "scripts/paper0/rob"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "t11_check_report.py").write_text("print('clean file')\n")
    (scripts / "test_t11_check_report.py").write_text("print('clean test')\n")
    (root / t11.REPORT_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / t11.REPORT_REL).write_text("clean report\n")
    rep = t11.token_scan(root, t11.RUN_DIR_REL, t11.REPORT_REL)
    assert rep["credential_hits"] == 0
    assert rep["token_files_opened"] is False
    fake = "hf" + "_" + "A" * 24
    (root / t11.REPORT_REL).write_text("leak: " + fake + "\n")
    rep2 = t11.token_scan(root, t11.RUN_DIR_REL, t11.REPORT_REL)
    assert rep2["credential_hits"] >= 1
    assert rep2["token_files_opened"] is False
    # a public 40-hex revision is allowlisted only when present in a manifest
    (scripts / "t11_check_report.py").write_text("print('clean file')\n")
    rev = _hex40("some public revision")
    (root / t11.REPORT_REL).write_text("rev " + rev + "\n")
    _wj(root / t11.T1_MANIFEST, {"hf_revision": rev})
    rep3 = t11.token_scan(root, t11.RUN_DIR_REL, t11.REPORT_REL)
    assert rep3["credential_hits"] == 0
    assert rep3["allowlisted_hits"] >= 1
