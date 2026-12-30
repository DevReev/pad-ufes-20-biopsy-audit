#!/usr/bin/env python3
"""Synthetic-fixture tests for t10_figures.py (Mac only; no real data).

Protocol banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

All fixtures are synthetic JSONs created under tmp_path; no dataset, image,
label, feature or per-patient row is read. Token-shaped literals are built at
runtime by concatenation and never written as literals in this file.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
SCRIPT = HERE / "t10_figures.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t10_figures as T10  # noqa: E402


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n",
                 encoding="utf-8")
    return p


def _resolve(path_str):
    p = Path(path_str)
    if not p.is_absolute():
        p = MEDCV / p
    return p


# --------------------------------------------------------------------------- #
# Synthetic data generators
# --------------------------------------------------------------------------- #
def _delta_values(bb, pooling, est, salt_idx):
    if est == "delta_select":
        if bb == "dinov2ref" and pooling == "max":
            vals = [0.100, 0.102, 0.104, 0.106, 0.108, 0.110, 0.112, 0.114,
                    0.116, -0.005]
            return vals[salt_idx]
        if bb == "clip" and pooling == "max":
            return round(-0.020 - 0.001 * salt_idx, 6)
        if bb == "convnext" and pooling == "max":
            return round(0.120 + 0.002 * salt_idx, 6)
        if bb == "dinov2ref" and pooling == "mean":
            return round(0.110 + 0.001 * salt_idx, 6)
        if bb == "clip" and pooling == "mean":
            return round(0.020 + 0.001 * salt_idx, 6)
        if bb == "convnext" and pooling == "mean":
            return round(0.130 + 0.001 * salt_idx, 6)
        return round(0.050 + 0.001 * salt_idx
                     + (0.002 if pooling == "mean" else 0.0), 6)
    if est == "delta_images":
        return round(-0.010 - 0.001 * salt_idx
                     + (0.001 if pooling == "mean" else 0.0), 6)
    return round(0.010 + 0.001 * salt_idx
                 + (0.002 if pooling == "mean" else 0.0), 6)


def _b3_values(bb, pooling, est):
    idx = T10.BACKBONES.index(bb)
    if est == "delta_select":
        return round(0.350 + 0.010 * idx
                     + (0.002 if pooling == "mean" else 0.0), 6)
    if est == "delta_images":
        return round(-0.010 + 0.001 * idx, 6)
    return round(0.020 + 0.001 * idx, 6)


ARM_COUNTS = {
    "A": {"n_patients": 100, "n_positive_patients": 50,
          "n_negative_patients": 50, "n_images": 160},
    "B": {"n_patients": 60, "n_positive_patients": 50,
          "n_negative_patients": 10, "n_images": 90},
    "C": {"n_patients": 60, "n_positive_patients": 50,
          "n_negative_patients": 10, "n_images": 90},
    "A_restricted": {"n_patients": 60, "n_positive_patients": 50,
                     "n_negative_patients": 10, "n_images": 110},
}


def _arms_from_deltas(ds, di, dt, bb_idx, salt_idx):
    a = 0.900
    ar = a - ds
    b = ar - di
    c = b - dt
    vals = {"A": a, "B": b, "C": c, "A_restricted": ar}
    arms = {}
    for arm_idx, arm in enumerate(T10.ARMS):
        arms[arm] = {
            "auroc": round(vals[arm], 6),
            "sensitivity_at_spec_0_90": {
                "sensitivity": round(0.60 + 0.01 * arm_idx
                                     + 0.001 * salt_idx, 6),
                "achieved_specificity": round(0.90 + 0.005 * arm_idx, 6),
                "target_specificity": 0.9,
                "threshold_percentile": 90.0,
            },
            "calibration": {
                "slope": round(1.0 + 0.01 * arm_idx + 0.001 * bb_idx, 6),
                "intercept": round(-0.20 + 0.05 * arm_idx, 6),
                "n_patients": ARM_COUNTS[arm]["n_patients"],
                "method": "synthetic",
            },
            "ci": None,
            "n_patients": ARM_COUNTS[arm]["n_patients"],
            "n_images": ARM_COUNTS[arm]["n_images"],
            "n_positive_patients": ARM_COUNTS[arm]["n_positive_patients"],
            "n_negative_patients": ARM_COUNTS[arm]["n_negative_patients"],
            "uses_A_fitted_models": arm in ("B", "A_restricted"),
        }
    return arms


def _grid_config(bb, bb_idx, salt_idx, pooling, salt, banner):
    if salt == "b3-fold":
        ds = _b3_values(bb, pooling, "delta_select")
        di = _b3_values(bb, pooling, "delta_images")
        dt = _b3_values(bb, pooling, "delta_train")
    else:
        ds = _delta_values(bb, pooling, "delta_select", salt_idx)
        di = _delta_values(bb, pooling, "delta_images", salt_idx)
        dt = _delta_values(bb, pooling, "delta_train", salt_idx)
    cid = "%s__%s__%s" % (bb, salt, pooling)
    return {
        "task": "p0-" + T10.TASK_OF_BACKBONE[bb],
        "banner": banner,
        "stamp": T10.STAMP,
        "status": "OK",
        "config_id": cid,
        "backbone": bb,
        "salt": salt,
        "pooling": pooling,
        "arms": _arms_from_deltas(ds, di, dt, bb_idx, salt_idx),
        "arm_counts": ARM_COUNTS,
        "primary_delta_select": {"point": round(ds, 6), "ci": None,
                                 "superseded_not_protocol_ci": True},
        "secondary_deltas": {
            "delta_images": {"point": round(di, 6), "ci": None,
                             "superseded_not_protocol_ci": True},
            "delta_train": {"point": round(dt, 6), "ci": None,
                            "superseded_not_protocol_ci": True},
        },
        "mechanism": {
            "identity_residual": 1e-16,
            "identity_tolerance": 1e-9,
            "identity_estimate": round(ds, 6),
            "identity_applicable": True,
        },
    }


def _protocol_bootstrap(bb, pooling, banner):
    ests = {}
    for est in T10.DELTA_ESTIMANDS:
        pp = {}
        for i, salt in enumerate(T10.PRESPECIFIED_SALTS):
            pp[salt] = round(_delta_values(bb, pooling, est, i), 6)
        point = round(sum(pp.values()) / len(pp), 6)
        ests[est] = {
            "point": point,
            "ci": [round(point - 0.03, 6), round(point + 0.06, 6)],
            "n_used": 5000,
            "n_dropped": 0,
            "per_partition_point": pp,
        }
    return {
        "task": "p0-" + T10.TASK_OF_BACKBONE[bb],
        "banner": banner,
        "stamp": T10.STAMP,
        "backbone": bb,
        "pooling": pooling,
        "seed": 20261220,
        "n_draws": 5000,
        "alpha": 0.05,
        "n_patients_full": 100,
        "n_patients_restricted": 60,
        "partition_salts": list(T10.PRESPECIFIED_SALTS),
        "estimands": ests,
    }


def _dup_cell(cid, analysis, bb, bb_idx, thr, pooling):
    ds = round(0.050 + 0.010 * bb_idx + 0.001 * thr
               + (0.002 if pooling == "mean" else 0.0)
               + (0.020 if analysis == "duplicate_collapsed" else 0.0), 6)
    di = round(-0.010 + 0.002 * bb_idx, 6)
    dt = round(0.010 + 0.001 * thr, 6)
    dc = analysis == "duplicate_collapsed"
    cohort = {
        "n_patients_before": 100,
        "n_patients_after": 90 if dc else 100,
        "n_patients_dropped": 10 if dc else 0,
        "n_images_before": 160,
        "n_images_after": 140 if dc else 160,
        "n_images_dropped": 20 if dc else 0,
        "n_collapse_groups": 3 if dc else 0,
        "n_images_in_collapse_groups": 6 if dc else 0,
        "n_patient_label_changes_vs_original_cohort": 1 if dc else 0,
    }
    arms = {arm: {"auroc": v}
            for arm, v in _arms_from_deltas(ds, di, dt, bb_idx, thr).items()
            for v in [v["auroc"]]}
    return {
        "task": "p0-fix1-t7",
        "banner": T10.BANNER,
        "stamp": T10.STAMP,
        "protocol_banner": T10.PROTOCOL_BANNER,
        "status": "OK",
        "cell_id": cid,
        "analysis": analysis,
        "backbone": bb,
        "threshold": thr,
        "pooling": pooling,
        "salt": "p0-split-01",
        "ci": None,
        "protocol_ci_computed": False,
        "arms": arms,
        "primary_delta_select": {"point": ds, "ci": None},
        "secondary_deltas": {"delta_images": {"point": di},
                             "delta_train": {"point": dt}},
        "cohort_counts": cohort,
    }


def _synthetic_neg_tables():
    groups = ["kept", "removed", "all_negatives"]
    splits = ["all", "biopsied", "non_biopsied"]
    classes = ["ACK", "NEV", "SEK"]

    def by_class(g_idx, sp_idx):
        return {"by_class": {c: {"n": 10 + i + g_idx + sp_idx,
                                 "pct": round(30.0 + i, 4)}
                             for i, c in enumerate(classes)},
                "counts_sum": 33, "denominator": 33, "n_images": 33,
                "pct_sum": 100.0}

    diag = {
        "image_level": {
            "groups": {g: {sp: by_class(gi, si) for si, sp in
                           enumerate(splits)}
                       for gi, g in enumerate(groups)},
            "split_note": "synthetic split note",
        },
        "patient_level": {
            "groups": {g: {"by_class": {c: {"n": 7 + i + gi,
                                            "pct": round(15.0 + i, 4)}
                                        for i, c in enumerate(classes)},
                           "counts_sum_may_overlap": 24,
                           "denominator": 20, "n_patients": 20,
                           "overlap_rule": "synthetic overlap rule"}
                       for gi, g in enumerate(groups)},
            "overlap_rule": "synthetic overlap rule",
        },
    }
    bands = ["<40", "40-49", "50-59", "60-69", "70-79", ">=80",
             "inconsistent", "missing/invalid"]
    age_band = {"groups": {
        g: {"by_band": {b: {"n": 2 + i + gi,
                            "pct": round(5.0 + 2 * i, 4)}
                        for i, b in enumerate(bands)},
            "counts_sum": 20, "denominator": 20,
            "inconsistent_count": {"n": 2 + gi, "denominator": 20,
                                   "pct": round(10.0 + 5 * gi, 4)},
            "n_patients": 20, "pct_sum": 100.0}
        for gi, g in enumerate(groups)}}
    cats = ["I", "II", "III", "IV", "V", "VI", "inconsistent", "unknown"]
    mapping = {
        "blank_or_other": "unknown",
        "conflict_across_rows": "inconsistent",
        "numeric_integral_to_roman": {"1": "I", "2": "II", "3": "III",
                                      "4": "IV", "5": "V", "6": "VI"},
        "roman_accepted": ["I", "II", "III", "IV", "V", "VI"],
        "rule": "synthetic fitzpatrick mapping rule",
    }
    fitz_groups = {}
    for gi, g in enumerate(groups):
        fitz_groups[g] = {
            "by_category": {c: {"n": 1 + i + gi, "pct": round(4.0 + i, 4)}
                            for i, c in enumerate(cats)},
            "counts_sum": 20, "denominator": 20, "mapping": mapping,
            "n_patients": 20, "pct_sum": 100.0,
        }
    raw_counts = {"all_images": {
        "counts": {"1.0": {"n": 12, "pct": 6.0},
                   "blank": {"n": 90, "pct": 45.0}},
        "counts_sum": 102, "denominator": 102, "pct_sum": 100.0,
    }, "groups": {}}
    for gi, g in enumerate(groups):
        raw_counts["groups"][g] = {
            "counts": {"1.0": {"n": 2 + gi, "pct": 10.0},
                       "blank": {"n": 15 + gi, "pct": 75.0}},
            "counts_sum": 18, "denominator": 18, "pct_sum": 100.0,
        }
    fitz = {"groups": fitz_groups, "raw_code_counts": raw_counts}
    regions = ["FACE", "ARM", "BACK"]
    region = {"image_level": {
        "groups": {g: {sp: {
            "by_region": {rg: {"n": 3 + i + si, "pct": round(10.0 + i, 4)}
                          for i, rg in enumerate(regions)},
            "counts_sum": 15, "denominator": 15, "n_images": 15,
            "pct_sum": 100.0}
            for si, sp in enumerate(splits)}
            for g in groups},
        "split_note": "synthetic split note",
    }}
    ipp = {"groups": {
        g: {"bins": {"1": {"n": 10 + gi, "pct": 50.0},
                     "2": {"n": 5, "pct": 25.0},
                     ">=10": {"n": 1, "pct": 5.0}},
            "counts_sum": 20, "denominator": 20, "max": 5, "mean": 1.5,
            "median": 1.0, "min": 1,
            "n_images_biopsied_total": 18, "n_images_non_biopsied_total": 82,
            "n_images_total": 100, "n_patients": 20, "pct_sum": 100.0}
        for gi, g in enumerate(groups)}}
    isp_groups = {}
    for gi, g in enumerate(groups):
        isp_groups[g] = {
            "common_sizes": {
                "n_distinct_sizes": 30 + gi,
                "n_images_covered": 100,
                "n_images_other_sizes": 80,
                "n_other_sizes": 70,
                "top": [{"height": 750 + 10 * i, "n": 3 + i,
                         "pct": round(3.0 + i, 4),
                         "size": "%dx%d" % (750 + 10 * i, 750 + 10 * i),
                         "width": 750 + 10 * i}
                        for i in range(2)],
                "top_k": 10,
            },
            "denominator": 20, "denominator_images": 100,
            "distinct_sizes_per_patient": {
                "by_distinct_count": {"1": {"n": 10, "pct": 50.0},
                                      "2": {"n": 10, "pct": 50.0}},
                "counts_sum": 20, "max": 3, "mean": 1.5, "median": 1.0,
                "min": 1, "n_patients": 20, "pct_sum": 100.0,
            },
            "n_images": 100, "n_patients": 20,
            "patients_mixed_sizes": {"n": 8 + gi, "pct": 40.0},
            "patients_one_size": {"n": 12 - gi, "pct": 60.0},
            "size_distribution": {
                "area_px": {"max": 900000, "mean": 500000.0,
                            "median": 400000.0, "min": 20000, "n": 100},
                "height": {"max": 1200, "mean": 800.0, "median": 750.0,
                           "min": 100, "n": 100},
                "width": {"max": 1200, "mean": 800.0, "median": 750.0,
                          "min": 100, "n": 100},
            },
        }
    image_size = {
        "derivation": {
            "description": "synthetic header derivation",
            "height_column": None, "width_column": None,
            "image_header_bytes_read": 5000,
            "images_opened_for_headers": 160,
            "n_duplicate_image_keys": 0, "source": "image_headers",
        },
        "groups": isp_groups,
    }
    device = {
        "aggregates": None,
        "candidate_tokens_checked": ["width", "height", "device"],
        "denominator": 100,
        "device_fields": {
            "denominator_all_images": 160,
            "matched_column_non_null_counts": {},
            "matched_columns": [],
            "n_matched_columns": 0,
            "present": False,
            "statement": "synthetic: no device columns",
        },
        "matched_columns": [],
        "n_metadata_columns": 26,
        "present": False,
        "status": "absent",
    }
    return {
        "diagnosis_mix": diag, "age_band": age_band,
        "fitzpatrick": fitz, "region": region,
        "images_per_patient": ipp,
        "image_size_per_patient": image_size,
        "image_size_device": device,
    }


def build_fixture(tmp_path):
    root = tmp_path / "inputs"
    meta = {"configs": {}, "primary": {}, "figs": {}}

    # ---- grid tickets fix1-t3/4/5/6 ----
    for bb_idx, bb in enumerate(T10.BACKBONES):
        task = T10.TASK_OF_BACKBONE[bb]
        task_dir = root / task
        banner = (T10.PROTOCOL_BANNER if bb == T10.SUPPLEMENTARY_BACKBONE
                  else T10.BANNER)
        entries = []
        meta["configs"][bb] = {}
        for salt_idx, salt in enumerate(T10.SALTS):
            meta["configs"][bb][salt] = {}
            cfg_idx = (0 if salt == T10.SEEN_SALT
                       else T10.PRESPECIFIED_SALTS.index(salt))
            for pooling in T10.POOLINGS:
                obj = _grid_config(bb, bb_idx, cfg_idx, pooling, salt,
                                   banner)
                cid = obj["config_id"]
                out_p = _write_json(task_dir / "out" / ("%s.json" % cid),
                                    obj)
                pulled_p = _write_json(
                    task_dir / "pulled" / "out" / ("%s.json" % cid), obj)
                entries.append({
                    "config_id": cid, "status": "OK",
                    "final_json_sha256": _sha(out_p),
                    "source_json_sha256": _sha(pulled_p),
                })
                if salt != "b3-fold":
                    meta["configs"][bb][salt][pooling] = obj
        pb_entries = []
        for pooling in T10.POOLINGS:
            pbo = _protocol_bootstrap(bb, pooling, banner)
            fn = "protocol_bootstrap__%s__%s.json" % (bb, pooling)
            out_p = _write_json(task_dir / "out" / fn, pbo)
            pulled_p = _write_json(task_dir / "pulled" / "out" / fn, pbo)
            pb_entries.append({
                "backbone": bb, "file": fn, "pooling": pooling,
                "n_draws": 5000,
                "final_sha256": _sha(out_p),
                "source_sha256": _sha(pulled_p),
            })
            if bb == "dinov2ref" and pooling == "max":
                meta["primary"][pooling] = pbo
        man = {"task": "p0-" + task, "backbone": bb, "banner": banner,
               "stamp": T10.STAMP, "all_complete": True}
        m_out = _write_json(task_dir / "out" / "manifest.json", man)
        m_pulled = _write_json(task_dir / "pulled" / "out" / "manifest.json",
                               man)
        fr = {
            "task": "p0-" + task, "banner": T10.BANNER,
            "stamp": T10.STAMP, "aggregate_only_ok": True,
            "allowlist_ok": True, "n_configs_finalized": 22,
            "n_protocol_bootstrap_files": 2,
            "final_manifest_sha256": _sha(m_out),
            "pulled_manifest_sha256": _sha(m_pulled),
            "configs": entries,
            "protocol_bootstrap_files": pb_entries,
        }
        _write_json(task_dir / "out" / "finalize_record.json", fr)

    # ---- fix1-t7 duplicate analyses ----
    td7 = root / "fix1-t7"
    out7 = td7 / "out"
    cells_manifest = {}
    ff7 = {}
    for cid in T10.DUP_CELL_IDS:
        parts = cid.split("__")
        analysis, bb, thr_s, pooling = parts
        bb_idx = T10.BACKBONES.index(bb)
        thr = int(thr_s[1:])
        obj = _dup_cell(cid, analysis, bb, bb_idx, thr, pooling)
        p = _write_json(out7 / "cells" / ("%s.json" % cid), obj)
        cells_manifest[cid] = {"status": "OK", "bytes": p.stat().st_size,
                               "sha256": _sha(p)}
        ff7["out/cells/%s.json" % cid] = _sha(p)
    summary = {"task": "p0-fix1-t7", "banner": T10.BANNER,
               "stamp": T10.STAMP, "status": "OK",
               "n_cells_complete": 36, "n_cells_expected": 36, "cells": []}
    sum_p = _write_json(out7 / "dup_summary.json", summary)
    ff7["out/dup_summary.json"] = _sha(sum_p)
    man7 = {
        "task": "p0-fix1-t7", "banner": T10.BANNER, "stamp": T10.STAMP,
        "protocol_banner": T10.PROTOCOL_BANNER, "status": "OK",
        "n_cells_complete": 36, "n_cells_expected": 36,
        "summary": {"file": "dup_summary.json", "bytes": sum_p.stat().st_size,
                    "sha256": _sha(sum_p)},
        "cells": cells_manifest,
        "final_files_sha256": ff7,
    }
    man7_p = _write_json(out7 / "manifest.json", man7)
    fr7 = {
        "task": "p0-fix1-t7", "banner": T10.BANNER, "stamp": T10.STAMP,
        "protocol_banner": T10.PROTOCOL_BANNER, "ok": True,
        "status": "PASS", "n_cells": 36, "n_cells_complete": 36,
        "n_cells_expected": 36, "summary_sha256": _sha(sum_p),
        "final_manifest_sha256": _sha(man7_p),
        "verify": {"ok": True, "checks": {
            "cell_shas_match_manifest": True,
            "cells_aggregate_only": True,
        }},
    }
    _write_json(out7 / "finalize_record.json", fr7)

    # ---- fix1-t8 negatives description ----
    td8 = root / "fix1-t8"
    out8 = td8 / "out"
    cohort = {
        "n_patients": 100, "n_positive_patients": 50,
        "n_negative_patients": 50, "n_images": 160,
        "n_biopsied_images": 90, "n_biopsied_patients": 60,
        "n_biopsied_positive_patients": 50,
        "n_biopsied_negative_patients": 10,
        "n_kept_negative_patients": 10, "n_kept_positive_patients": 50,
        "n_removed_negative_patients": 40, "n_non_biopsied_images": 70,
        "n_negative_kept_plus_removed": 50,
        "kept_plus_removed_equals_n_negative": True,
        "class_counts": {"ACK": 30, "BCC": 40, "MEL": 5, "NEV": 12,
                         "SCC": 8, "SEK": 8},
        "n_label_disagreements_biopsied_vs_all": 0,
    }
    res8 = {
        "task": "p0-fix1-t8", "status": "OK", "banner": T10.BANNER,
        "stamp": T10.STAMP, "cohort": cohort,
        "kept_plus_removed_equals_n_negative": True,
        "verification": {
            "counts_match": True, "class_counts_match": True,
            "kept_plus_removed_equals_730": True,
            "counts_mismatches": [], "table_problems": [],
        },
        "tables_present": list(T10.NEG_TABLES),
        "tables": _synthetic_neg_tables(),
        "groups_order": ["kept", "removed", "all_negatives"],
        "definitions": {"negative_patient": "synthetic definition"},
    }
    res8_p = _write_json(out8 / "p0r8_result.json", res8)
    events_p = out8 / "p0r8_events.jsonl"
    events_p.write_text(json.dumps({"event": "emit", "n": 1}) + "\n",
                        encoding="utf-8")
    man8 = {
        "task": "p0-fix1-t8", "banner": T10.BANNER, "stamp": T10.STAMP,
        "status": "OK",
        "files": {
            "p0r8_result.json": {"bytes": res8_p.stat().st_size,
                                 "sha256": _sha(res8_p)},
            "p0r8_events.jsonl": {"bytes": events_p.stat().st_size,
                                  "sha256": _sha(events_p)},
        },
    }
    _write_json(out8 / "p0r8_manifest.json", man8)
    fin8 = {
        "task": "p0-fix1-t8", "banner": T10.BANNER, "stamp": T10.STAMP,
        "ok": True, "status": "PASS",
        "checks": {"results_sha256": _sha(res8_p),
                   "manifest_matches_files": True,
                   "all_tables_present": True,
                   "aggregate_only": True},
    }
    _write_json(td8 / "finalize.json", fin8)

    # ---- pins ----
    pins = {
        "t3_finalize_sha256": _sha(root / "fix1-t3/out/finalize_record.json"),
        "t4_finalize_sha256": _sha(root / "fix1-t4/out/finalize_record.json"),
        "t5_finalize_sha256": _sha(root / "fix1-t5/out/finalize_record.json"),
        "t6_finalize_sha256": _sha(root / "fix1-t6/out/finalize_record.json"),
        "t7_finalize_sha256": _sha(root / "fix1-t7/out/finalize_record.json"),
        "t8_finalize_sha256": _sha(root / "fix1-t8/finalize.json"),
    }
    pins_path = _write_json(tmp_path / "pins.json", pins)

    # expected primary values
    ds_vals = [pp for pp in meta["primary"]["max"]["estimands"]
               ["delta_select"]["per_partition_point"].values()]
    meta["expected_primary"] = {
        "delta_select_point": sum(ds_vals) / len(ds_vals),
        "delta_select_positive": sum(1 for v in ds_vals if v > 0),
        "delta_select_negative": sum(1 for v in ds_vals if v < 0),
        "b3_fold_delta_select": _b3_values("dinov2ref", "max",
                                           "delta_select"),
        "ci": meta["primary"]["max"]["estimands"]["delta_select"]["ci"],
    }
    return root, pins_path, meta


def run_cli(args, cwd=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT)] + [str(a) for a in args],
        cwd=str(cwd or MEDCV), text=True, capture_output=True, timeout=180)


def _render(tmp_path):
    root, pins_path, meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    res = run_cli(["--inputs-root", root, "--out-dir", out,
                   "--pins-json", pins_path])
    assert res.returncode == 0, res.stderr
    manifest = json.loads((out / "figures_manifest.json").read_text())
    tables = json.loads((out / "tables.json").read_text())
    inputs_manifest = json.loads((out / "inputs_manifest.json").read_text())
    return root, pins_path, meta, out, manifest, tables, inputs_manifest


# --------------------------------------------------------------------------- #
# Tag checker helpers
# --------------------------------------------------------------------------- #
def _is_source_tag(o):
    return (isinstance(o, dict) and "value" in o and "source_path" in o
            and "source_sha256" in o and "json_path" in o)


def _is_derived_tag(o):
    return (isinstance(o, dict) and "value" in o and "formula" in o
            and "sources" in o)


def _untagged_numbers(obj, path="$"):
    bad = []
    if _is_source_tag(obj) or _is_derived_tag(obj):
        return bad
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += _untagged_numbers(v, path + "." + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += _untagged_numbers(v, "%s[%d]" % (path, i))
    elif isinstance(obj, (int, float, bool)):
        bad.append((path, obj))
    return bad


def _all_source_tags(obj):
    if _is_source_tag(obj):
        yield obj
        return
    if _is_derived_tag(obj):
        for s in obj["sources"]:
            yield from _all_source_tags(s)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _all_source_tags(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _all_source_tags(v)


def _check_source_tags(obj, label):
    checked = {}
    for tag in _all_source_tags(obj):
        assert len(tag["source_sha256"]) == 64, tag
        assert isinstance(tag["json_path"], str) and tag["json_path"], tag
        p = _resolve(tag["source_path"])
        assert p.is_file(), tag
        if str(p) not in checked:
            checked[str(p)] = _sha(p)
        assert checked[str(p)] == tag["source_sha256"], (label, tag)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
def test_constants():
    assert T10.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert T10.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert T10.PROTOCOL_BANNER == (
        "Paper 0, frozen protocol v1.0; pre-specified analysis")
    assert T10.PROTOCOL_SHA256 == (
        "8cbe80aed184fbd8f96a51e520796d45076b5bcbf647dad98075d008c9a9f7aa")
    assert T10.PROTOCOL_BACKBONES == ("dinov2ref", "clip", "convnext")
    assert T10.BACKBONES == ("dinov2ref", "clip", "convnext", "dinov2cx11")
    assert T10.SUPPLEMENTARY_BACKBONE == "dinov2cx11"
    assert len(T10.SALTS) == 11
    assert len(T10.PRESPECIFIED_SALTS) == 10
    assert T10.SALTS[0] == "b3-fold"
    assert len(T10.ARMS) == 4
    assert T10.N_GRID_CONFIGS == 88
    assert T10.N_DUP_CELLS == 36
    assert len(T10.DUP_CELL_IDS) == 36
    assert T10.SEEN_LABEL == "SEEN, excluded from primary"
    assert T10.SUPP_LABEL == "supplementary (seen-pipeline)"
    assert T10.DUP_CI_NOTE == "not defined for single-partition cells"
    assert len(T10.PINNED_T3_FINALIZE_SHA256) == 64
    assert len(T10.PINNED_T4_FINALIZE_SHA256) == 64
    assert len(T10.PINNED_T5_FINALIZE_SHA256) == 64
    assert len(T10.PINNED_T6_FINALIZE_SHA256) == 64
    assert len(T10.PINNED_T7_FINALIZE_SHA256) == 64
    assert len(T10.PINNED_T8_FINALIZE_SHA256) == 64
    assert len(T10.PIN_KEYS) == 6


# --------------------------------------------------------------------------- #
# End-to-end synthetic fixture run
# --------------------------------------------------------------------------- #
def test_synthetic_fixture_end_to_end(tmp_path):
    root, pins_path, meta, out, manifest, tables, im = _render(tmp_path)

    # ---- manifest / banners ----
    assert manifest["protocol_banner"] == T10.PROTOCOL_BANNER
    assert manifest["banner"] == T10.BANNER
    assert manifest["stamp"] == T10.STAMP
    assert manifest["task"] == T10.TASK_ID
    assert tables["protocol_banner"] == T10.PROTOCOL_BANNER
    assert tables["banner"] == T10.BANNER
    assert tables["stamp"] == T10.STAMP
    assert im["protocol_banner"] == T10.PROTOCOL_BANNER
    assert im["banner"] == T10.BANNER
    assert im["stamp"] == T10.STAMP
    for section in ("primary", "grid", "duplicates",
                    "negatives_description"):
        assert tables[section]["protocol_banner"] == T10.PROTOCOL_BANNER
        assert tables[section]["banner"] == T10.BANNER
        assert tables[section]["stamp"] == T10.STAMP
    for key in ("inputs_manifest", "tables_json", "tables_md", "outputs",
                "tool_versions", "pins", "checks"):
        assert key in manifest
    assert "matplotlib" in manifest["tool_versions"]

    # ---- inputs manifest (4*(1+1+1+44+4) + 39 + 5 = 248) ----
    assert im["n_input_files"] == 4 * (3 + 22 * 2 + 2 * 2) + 39 + 5
    assert manifest["n_input_files"] == im["n_input_files"]
    assert len(im["inputs"]) == im["n_input_files"]
    for rec in im["inputs"]:
        p = _resolve(rec["path"])
        assert p.is_file(), rec
        assert _sha(p) == rec["sha256"]
        assert rec["verified"] is True
        assert rec["bytes"] == p.stat().st_size
    pinned = [r for r in im["inputs"]
              if str(r["verified_against"]).startswith("pinned sha256")]
    assert len(pinned) == 6
    assert set(im["pins"]) == set(T10.PIN_KEYS)

    # ---- outputs complete ----
    assert set(manifest["outputs"]) == {"fig1", "fig2", "fig3"}
    for key, entry in manifest["outputs"].items():
        files = entry["files"]
        assert set(files) == {"pdf", "png"}
        for kind, rec in files.items():
            p = _resolve(rec["path"])
            assert p.is_file() and p.stat().st_size == rec["bytes"] > 0
            assert _sha(p) == rec["sha256"]
        assert len(entry["trace"]) > 0
        for tr in entry["trace"]:
            assert len(tr["source_sha256"]) == 64
            assert tr["json_path"]
            p = _resolve(tr["source_path"])
            assert p.is_file() and _sha(p) == tr["source_sha256"]

    # ---- primary: mean over 10 p0-split partitions, b3-fold excluded ----
    P = tables["primary"]
    exp = meta["expected_primary"]
    ds = P["estimands"]["delta_select"]
    assert ds["point"]["value"] == pytest.approx(exp["delta_select_point"],
                                                 abs=1e-9)
    assert ds["ci_low"]["value"] == exp["ci"][0]
    assert ds["ci_high"]["value"] == exp["ci"][1]
    assert ds["n_used"]["value"] == 5000
    assert ds["n_dropped"]["value"] == 0
    assert ds["sign_count_positive"]["value"] == exp["delta_select_positive"]
    assert ds["sign_count_negative"]["value"] == exp["delta_select_negative"]
    assert exp["delta_select_positive"] == 9
    assert exp["delta_select_negative"] == 1
    assert len(P["per_partition"]) == 10
    assert [r["salt"] for r in P["per_partition"]] == list(
        T10.PRESPECIFIED_SALTS)
    # b3-fold point is stored only in the SEEN section and is NOT the primary
    assert P["b3_fold_seen"]["salt"] == "b3-fold"
    assert P["b3_fold_seen"]["label"] == T10.SEEN_LABEL
    b3pt = P["b3_fold_seen"]["points"]["delta_select"]["value"]
    assert b3pt == pytest.approx(exp["b3_fold_delta_select"], abs=1e-9)
    assert b3pt != pytest.approx(ds["point"]["value"])
    assert all(r["salt"] != "b3-fold" for r in P["per_partition"])
    # three-backbone mean signs (from bootstrap JSONs)
    three = P["three_backbone_mean_signs"]
    assert three["max"]["signs"]["dinov2ref"]["sign"] == "+"
    assert three["max"]["signs"]["clip"]["sign"] == "-"
    assert three["max"]["signs"]["convnext"]["sign"] == "+"
    assert three["max"]["n_positive"]["value"] == 2
    assert three["mean"]["signs"]["clip"]["sign"] == "+"
    assert three["mean"]["n_positive"]["value"] == 3
    assert set(three["max"]["signs"]) == set(T10.PROTOCOL_BACKBONES)
    assert "dinov2cx11" not in three["max"]["signs"]
    assert T10.SUPP_LABEL in P["supplementary_note"]

    # ---- full grid: all 88 configs, no cell omitted ----
    G = tables["grid"]
    cids = [r["config_id"] for r in G["configs"]]
    assert len(cids) == 88
    expected_ids = {"%s__%s__%s" % (bb, salt, pooling)
                    for bb in T10.BACKBONES for salt in T10.SALTS
                    for pooling in T10.POOLINGS}
    assert set(cids) == expected_ids
    assert len(set(cids)) == 88
    by_cid = {r["config_id"]: r for r in G["configs"]}
    seen_rows = [r for r in G["configs"] if r["salt"] == "b3-fold"]
    assert len(seen_rows) == 8
    for r in seen_rows:
        assert T10.SEEN_LABEL in r["labels"]
    supp_rows = [r for r in G["configs"] if r["backbone"] == "dinov2cx11"]
    assert len(supp_rows) == 22
    for r in supp_rows:
        assert T10.SUPP_LABEL in r["labels"]
    row = by_cid["dinov2ref__b3-fold__max"]
    assert row["labels"] == [T10.SEEN_LABEL]
    assert row["values"]["delta_select"]["value"] == pytest.approx(
        exp["b3_fold_delta_select"], abs=1e-9)
    need_fields = {"auroc_A", "auroc_B", "auroc_C", "auroc_A_restricted",
                   "delta_select", "delta_images", "delta_train",
                   "identity_residual", "identity_tolerance"}
    for arm in T10.ARMS:
        need_fields |= {"sensitivity_%s" % arm, "specificity_%s" % arm,
                        "calibration_slope_%s" % arm,
                        "calibration_intercept_%s" % arm}
    for r in G["configs"]:
        assert need_fields <= set(r["values"])
    # protocol CI rows: every backbone x pooling
    assert len(G["protocol_ci"]) == 8
    assert {(r["backbone"], r["pooling"]) for r in G["protocol_ci"]} == {
        (bb, pl) for bb in T10.BACKBONES for pl in T10.POOLINGS}
    for r in G["protocol_ci"]:
        assert set(r["estimands"]) == set(T10.DELTA_ESTIMANDS)
        for est in T10.DELTA_ESTIMANDS:
            e = r["estimands"][est]
            assert e["ci_low"]["value"] <= e["point"]["value"] <= e[
                "ci_high"]["value"]
            assert e["n_used"]["value"] == 5000
        if r["backbone"] == "dinov2cx11":
            assert T10.SUPP_LABEL in r["labels"]
    # cohort counts from reference config arm_counts
    assert set(G["cohort_counts"]) == set(T10.ARMS)
    assert G["cohort_counts"]["A"]["n_patients"]["value"] == 100

    # ---- duplicates: all 36 cells ----
    D = tables["duplicates"]
    assert len(D["cells"]) == 36
    dcids = [r["cell_id"] for r in D["cells"]]
    assert set(dcids) == set(T10.DUP_CELL_IDS)
    assert len(set(dcids)) == 36
    for r in D["cells"]:
        assert r["ci_note"] == T10.DUP_CI_NOTE
        assert r["threshold"]["value"] in T10.DUP_THRESHOLDS
        v = r["values"]
        for field in ("auroc_A", "auroc_B", "auroc_C", "auroc_A_restricted",
                      "delta_select", "delta_images", "delta_train",
                      *T10.DUP_CELL_FIELDS):
            assert field in v
        assert v["n_patients_dropped"]["value"] == (
            10 if r["analysis"] == "duplicate_collapsed" else 0)
        assert v["n_images_dropped"]["value"] == (
            20 if r["analysis"] == "duplicate_collapsed" else 0)
    assert sum(1 for r in D["cells"]
               if r["analysis"] == "duplicate_collapsed") == 18
    assert sum(1 for r in D["cells"] if r["pooling"] == "max") == 18

    # ---- negatives description tables ----
    N = tables["negatives_description"]
    assert set(N["tables"]) == set(T10.NEG_TABLES)
    assert len(N["tables_present"]) == 7
    assert N["tables"]["image_size_device"]["present"]["value"] is False
    assert T10.BANNER in [N["banner"], N["protocol_banner"]]
    # age-inconsistency count for kept vs removed
    for g in ("kept", "removed", "all_negatives"):
        ic = N["tables"]["age_band"]["groups"][g]["inconsistent_count"]
        assert "n" in ic and "denominator" in ic and "pct" in ic
    assert N["tables"]["fitzpatrick"]["groups"]["kept"]["mapping"][
        "numeric_integral_to_roman"]["2"] == "II"

    # ---- every number in tables.json is tagged; tags verify ----
    assert _untagged_numbers(tables) == []
    _check_source_tags(tables, "tables.json")
    _check_source_tags(manifest["outputs"], "figure traces")
    assert T10.assert_aggregate_only(tables, max_list=1000) == []
    assert T10.assert_aggregate_only(manifest, max_list=1000) == []
    assert T10.assert_aggregate_only(im, max_list=1000) == []
    assert T10.assert_aggregate_only({"patient_id": ["x"]}) != []

    # ---- tables.md ----
    md = (out / "tables.md").read_text()
    assert T10.PROTOCOL_BANNER in md
    assert T10.BANNER in md
    assert T10.STAMP in md
    assert T10.SEEN_LABEL in md
    assert T10.SUPP_LABEL in md
    assert T10.DUP_CI_NOTE in md
    for cid in expected_ids:
        assert cid in md, cid
    for cid in T10.DUP_CELL_IDS:
        assert cid in md, cid
    # every markdown table row has a Source column and sha256
    table_rows = [ln for ln in md.splitlines()
                  if ln.startswith("| ") and "---" not in ln]
    for ln in table_rows:
        assert "Source" in ln or "source" in ln or "sha256:" in ln or \
            ln.startswith("| config_id") or ln.startswith("| cell_id")

    # ---- NOTES.md ----
    notes = (out / "NOTES.md").read_text()
    assert T10.PROTOCOL_BANNER in notes and T10.BANNER in notes
    assert T10.STAMP in notes
    assert "SEEN, excluded from primary" in notes
    assert "supplementary (seen-pipeline)" in notes
    assert "Delta_select" in notes

    # ---- no wording bans in outputs ----
    text = (out / "tables.json").read_text() + md + notes
    for banned in ("confirmatory", "material", "groundbreaking"):
        assert banned not in text.lower()


# --------------------------------------------------------------------------- #
# Fail-closed paths
# --------------------------------------------------------------------------- #
def _assert_failed_without_outputs(root, pins_path, out, needle):
    res = run_cli(["--inputs-root", root, "--out-dir", out,
                   "--pins-json", pins_path])
    assert res.returncode != 0, res.stdout
    assert needle in res.stderr, res.stderr
    assert not (out / "figures_manifest.json").exists()
    assert not (out / "figures").exists()


def test_missing_config_fails_closed(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    missing = root / "fix1-t4" / "out" / "clip__p0-split-05__max.json"
    missing.unlink()
    _assert_failed_without_outputs(root, pins_path, out, "missing config")


def test_hash_mismatch_fails_closed(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    p = root / "fix1-t3" / "out" / "dinov2ref__b3-fold__max.json"
    obj = json.loads(p.read_text())
    obj["elapsed_s"] = 1.0
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    _assert_failed_without_outputs(root, pins_path, out,
                                   "out sha256 != finalize_record")


def test_wrong_pin_fails_closed(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    pins = json.loads(pins_path.read_text())
    pins["t3_finalize_sha256"] = "0" * 64
    pins_path.write_text(json.dumps(pins))
    _assert_failed_without_outputs(root, pins_path, out,
                                   "fix1-t3 finalize anchor sha256 mismatch")


def test_bad_t8_result_hash_fails(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    p = root / "fix1-t8" / "out" / "p0r8_result.json"
    obj = json.loads(p.read_text())
    obj["elapsed_s"] = 999.0
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    _assert_failed_without_outputs(root, pins_path, out,
                                   "fix1-t8 result sha256")


def test_forbidden_key_fails_closed(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    task_dir = root / "fix1-t3"
    cid = "dinov2ref__b3-fold__max"
    cp = task_dir / "out" / ("%s.json" % cid)
    obj = json.loads(cp.read_text())
    obj["patient_id"] = ["PATIENT-CANARY"]
    cp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    fr_path = task_dir / "out" / "finalize_record.json"
    fr = json.loads(fr_path.read_text())
    for ent in fr["configs"]:
        if ent["config_id"] == cid:
            ent["final_json_sha256"] = _sha(cp)
    fr_path.write_text(json.dumps(fr, indent=1, sort_keys=True) + "\n")
    pins = json.loads(pins_path.read_text())
    pins["t3_finalize_sha256"] = _sha(fr_path)
    pins_path.write_text(json.dumps(pins))
    _assert_failed_without_outputs(root, pins_path, out, "forbidden key")


def test_bootstrap_mean_identity_fails_closed(tmp_path):
    root, pins_path, _meta = build_fixture(tmp_path)
    out = tmp_path / "out"
    task_dir = root / "fix1-t3"
    fn = "protocol_bootstrap__dinov2ref__max.json"
    pp = task_dir / "out" / fn
    obj = json.loads(pp.read_text())
    obj["estimands"]["delta_select"]["point"] += 0.5
    text = json.dumps(obj, indent=1, sort_keys=True) + "\n"
    pp.write_text(text)
    (task_dir / "pulled" / "out" / fn).write_text(text)
    fr_path = task_dir / "out" / "finalize_record.json"
    fr = json.loads(fr_path.read_text())
    for ent in fr["protocol_bootstrap_files"]:
        if ent["file"] == fn:
            ent["final_sha256"] = _sha(pp)
            ent["source_sha256"] = _sha(pp)
    fr_path.write_text(json.dumps(fr, indent=1, sort_keys=True) + "\n")
    pins = json.loads(pins_path.read_text())
    pins["t3_finalize_sha256"] = _sha(fr_path)
    pins_path.write_text(json.dumps(pins))
    _assert_failed_without_outputs(root, pins_path, out,
                                   "point != mean over 10 pre-specified "
                                   "partitions")


# --------------------------------------------------------------------------- #
# PDF vector / PNG 300 dpi / banner labels
# --------------------------------------------------------------------------- #
def test_pdf_vector_png_300dpi_banner(tmp_path):
    _root, _pins, _meta, _out, manifest, _tables, _im = _render(tmp_path)
    for key, entry in manifest["outputs"].items():
        pdf = _resolve(entry["files"]["pdf"]["path"])
        raw = pdf.read_bytes()
        assert raw.startswith(b"%PDF")
        assert b"/Subtype /Image" not in raw  # vector only (no raster image)
        assert any(op in raw for op in (b" m\n", b" l\n", b" c\n", b" re\n"))
        assert T10.BANNER.encode("utf-8") in raw
        assert T10.STAMP.encode("utf-8") in raw
        assert T10.PROTOCOL_BANNER.encode("utf-8") in raw
        assert T10.SEEN_LABEL.encode("utf-8") in raw
        if shutil.which("pdftotext"):
            txt = subprocess.run(["pdftotext", str(pdf), "-"],
                                 text=True, capture_output=True, timeout=30)
            assert txt.returncode == 0
            assert T10.BANNER in txt.stdout
            assert T10.STAMP in txt.stdout
            assert T10.PROTOCOL_BANNER in txt.stdout
            assert T10.SEEN_LABEL in txt.stdout
            assert T10.SUPP_LABEL in txt.stdout
        png = _resolve(entry["files"]["png"]["path"])
        from PIL import Image
        with Image.open(png) as im:
            assert im.size[0] >= 2000 and im.size[1] >= 1500
            dpi = im.info.get("dpi")
            assert dpi is not None
            assert abs(float(dpi[0]) - 300.0) < 0.5
            assert abs(float(dpi[1]) - 300.0) < 0.5
        assert png.stat().st_size > 10000


# --------------------------------------------------------------------------- #
# Token scan
# --------------------------------------------------------------------------- #
def test_token_scan_zero_and_detects_fake_token(tmp_path):
    _root, _pins, _meta, out, _manifest, _tables, _im = _render(tmp_path)
    res = run_cli(["--token-scan", "--out-dir", out])
    assert res.returncode == 0, res.stderr
    rep = json.loads((out / "token_scan.json").read_text())
    assert rep["credential_hits"] == 0
    assert rep["token_files_opened"] is False
    assert rep["protocol_banner"] == T10.PROTOCOL_BANNER
    assert rep["banner"] == T10.BANNER
    assert rep["stamp"] == T10.STAMP
    assert rep["files_scanned"] >= 1

    fake = "".join(["h", "f", "_"]) + "A" * 24
    (out / "fake_note.txt").write_text("value: " + fake + "\n")
    res2 = run_cli(["--token-scan", "--out-dir", out])
    assert res2.returncode == 1
    rep2 = json.loads((out / "token_scan.json").read_text())
    assert rep2["credential_hits"] == 1
