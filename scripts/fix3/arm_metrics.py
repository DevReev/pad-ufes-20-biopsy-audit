#!/usr/bin/env python3
"""arm_metrics.py -- Paper 0 fix3 per-arm secondary-metric table (Mac, JSON only).

Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Coverage: every backbone x pooling (4 x 2) x arms A / B / C / A_restricted.
Values: mean over p0-split-01..10, plus min and max across partitions, of
  AUROC; sensitivity at specificity 0.90 with achieved specificity;
  calibration slope and intercept; AUPRC with its prevalence baseline.

Source: computed from the verified per-config JSONs only (fix1-t3/t4/t5/t6
out/*.json, 80 configs, pinned through each ticket's finalize_record anchor
and manifest hashes). Every value is tagged with its 10 source files,
their sha256 and JSON path.

Outputs (under --out-dir):
  arm_metrics.json
  arm_metrics.md

CLI:
  python3 scripts/paper0/fix3/arm_metrics.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix3 \
      [--pins-json PATH]
  python3 scripts/paper0/fix3/arm_metrics.py --token-scan \
      --out-dir runs/paper0/fix3
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import fix3_common as C

T10 = C.load_t10()

BACKBONES = T10.BACKBONES
PROTOCOL_BACKBONES = T10.PROTOCOL_BACKBONES
SUPPLEMENTARY_BACKBONE = T10.SUPPLEMENTARY_BACKBONE
BACKBONE_LABELS = T10.BACKBONE_LABELS
POOLINGS = T10.POOLINGS
ARMS = T10.ARMS
PARTITIONS = T10.PRESPECIFIED_SALTS
SALTS = T10.SALTS
TASK_OF_BACKBONE = T10.TASK_OF_BACKBONE
PIN_KEY_OF_BACKBONE = T10.PIN_KEY_OF_BACKBONE
STAMP = C.STAMP
BANNER = C.BANNER
PROTOCOL_BANNER = C.PROTOCOL_BANNER
PROTOCOL_SHA256 = C.PROTOCOL_SHA256
SUPP_LABEL = T10.SUPP_LABEL
SEEN_NOTE = "seen before the protocol, excluded from this table"

METRICS = (
    "auroc",
    "sensitivity",
    "achieved_specificity",
    "calibration_slope",
    "calibration_intercept",
    "auprc",
    "auprc_prevalence_baseline",
)

METRIC_SUFFIX = {
    "auroc": "auroc",
    "sensitivity": "sensitivity_at_spec_0_90.sensitivity",
    "achieved_specificity": "sensitivity_at_spec_0_90.achieved_specificity",
    "calibration_slope": "calibration.slope",
    "calibration_intercept": "calibration.intercept",
    "auprc": "auprc",
    "auprc_prevalence_baseline": "auprc_prevalence_baseline",
}

METRIC_LABELS = {
    "auroc": "AUROC",
    "sensitivity": "Sens@spec0.90",
    "achieved_specificity": "Achieved spec",
    "calibration_slope": "Cal slope",
    "calibration_intercept": "Cal intercept",
    "auprc": "AUPRC",
    "auprc_prevalence_baseline": "AUPRC baseline",
}


class Fix3Error(RuntimeError):
    """Fail-closed error."""


def _require(cond, msg):
    if not cond:
        raise Fix3Error(msg)


def dig(obj, dotted: str):
    cur = obj
    for key in dotted.split("."):
        if isinstance(cur, dict):
            if key not in cur:
                raise Fix3Error("missing JSON path: %s" % dotted)
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                idx = int(key)
            except ValueError:
                raise Fix3Error("bad list index in path: %s" % dotted)
            if idx < 0 or idx >= len(cur):
                raise Fix3Error("list index out of range: %s" % dotted)
            cur = cur[idx]
        else:
            raise Fix3Error("path descends into scalar: %s" % dotted)
    return cur


def _number(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    v = float(value)
    _require(math.isfinite(v), "%s is not finite" % what)
    return v


def _read_json(path, label):
    p = Path(path)
    _require(p.is_file(), "missing input %s (%s)" % (label, C.display_path(p)))
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Fix3Error("unparseable input %s: %s" % (label, exc))
    _require(isinstance(obj, dict), "input %s is not a JSON object" % label)
    probs = T10.assert_aggregate_only(obj, max_list=1000)
    _require(not probs, "%s is not aggregate-only: %s" % (label, probs[:3]))
    return obj


def _banner_ok(obj, label):
    _require(obj.get("banner") in (BANNER, PROTOCOL_BANNER),
             "%s banner mismatch" % label)


def load_grid_inputs(inputs_root, pins):
    """Verify pinned anchors + manifests + per-config JSONs; fail closed."""
    root = Path(inputs_root)
    records = []
    grid = {}
    anchors = {}

    def rec(path, sha, role, verified_against):
        records.append({
            "path": C.display_path(path),
            "bytes": int(Path(path).stat().st_size),
            "sha256": sha,
            "role": role,
            "verified_against": verified_against,
            "verified": True,
        })

    expected_ids = set()
    for salt in SALTS:
        for pooling in POOLINGS:
            expected_ids.add("%s__%s__%s" % ("%s", salt, pooling))

    for bb in BACKBONES:
        task = TASK_OF_BACKBONE[bb]
        task_full = "p0-" + task
        task_dir = root / task
        fr_path = task_dir / "out" / "finalize_record.json"
        fr = _read_json(fr_path, "%s finalize_record" % task)
        _require(fr.get("task") == task_full,
                 "%s finalize_record task mismatch" % task)
        _banner_ok(fr, "%s finalize_record" % task)
        _require(fr.get("stamp") == STAMP,
                 "%s finalize_record stamp mismatch" % task)
        _require(fr.get("aggregate_only_ok") is True,
                 "%s finalize aggregate_only_ok not true" % task)
        _require(fr.get("allowlist_ok") is True,
                 "%s finalize allowlist_ok not true" % task)
        fr_sha = C.sha256_file(fr_path)
        pin_key = PIN_KEY_OF_BACKBONE[bb]
        _require(fr_sha == pins[pin_key],
                 "%s finalize anchor sha256 mismatch: %s != pinned %s"
                 % (task, fr_sha, pins[pin_key]))
        rec(fr_path, fr_sha, "grid_finalize_anchor",
            "pinned sha256 (ticket)")
        anchors[task] = {"path": C.display_path(fr_path), "sha256": fr_sha}
        _require(int(fr.get("n_configs_finalized", -1)) == 22,
                 "%s finalize n_configs_finalized mismatch" % task)
        _require(int(fr.get("n_protocol_bootstrap_files", -1))
                 == len(POOLINGS),
                 "%s finalize n_protocol_bootstrap_files mismatch" % task)

        man_path = task_dir / "out" / "manifest.json"
        man = _read_json(man_path, "%s manifest" % task)
        man_sha = C.sha256_file(man_path)
        _require(man_sha == fr.get("final_manifest_sha256"),
                 "%s out manifest sha256 != finalize_record "
                 "final_manifest_sha256" % task)
        _banner_ok(man, "%s manifest" % task)
        _require(man.get("stamp") == STAMP,
                 "%s manifest stamp mismatch" % task)
        _require(man.get("task") == task_full,
                 "%s manifest task mismatch" % task)
        _require(man.get("backbone") == bb,
                 "%s manifest backbone mismatch" % task)
        _require(man.get("all_complete") is True,
                 "%s manifest all_complete not true" % task)
        rec(man_path, man_sha, "grid_manifest",
            "finalize_record.final_manifest_sha256")
        pman_path = task_dir / "pulled" / "out" / "manifest.json"
        _require(pman_path.is_file(),
                 "missing pulled manifest %s" % C.display_path(pman_path))
        pman_sha = C.sha256_file(pman_path)
        _require(pman_sha == fr.get("pulled_manifest_sha256"),
                 "%s pulled manifest sha256 != finalize_record "
                 "pulled_manifest_sha256" % task)
        rec(pman_path, pman_sha, "grid_manifest_pulled",
            "finalize_record.pulled_manifest_sha256")

        entries_list = dig(fr, "configs")
        _require(isinstance(entries_list, list) and len(entries_list) == 22,
                 "%s configs not a list of 22" % task)
        entries = {}
        for ent in entries_list:
            _require(isinstance(ent, dict),
                     "%s config entry not an object" % task)
            cid = ent.get("config_id")
            _require(isinstance(cid, str),
                     "%s config entry missing config_id" % task)
            _require(cid not in entries,
                     "%s duplicate config_id %s" % (task, cid))
            entries[cid] = ent
        expected_bb = {t % bb for t in expected_ids}
        _require(set(entries) == expected_bb,
                 "%s config set mismatch (expected %d configs)"
                 % (task, len(expected_bb)))

        grid[bb] = {}
        for pooling in POOLINGS:
            grid[bb][pooling] = {}
            for salt in PARTITIONS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                ent = entries[cid]
                _require(ent.get("status") == "OK", "%s status not OK" % cid)
                out_path = task_dir / "out" / ("%s.json" % cid)
                pulled_path = (task_dir / "pulled" / "out"
                               / ("%s.json" % cid))
                _require(out_path.is_file(),
                         "missing config %s" % C.display_path(out_path))
                _require(pulled_path.is_file(),
                         "missing pulled config %s"
                         % C.display_path(pulled_path))
                out_sha = C.sha256_file(out_path)
                pulled_sha = C.sha256_file(pulled_path)
                _require(out_sha == ent.get("final_json_sha256"),
                         "%s out sha256 != finalize_record "
                         "final_json_sha256" % cid)
                _require(pulled_sha == ent.get("source_json_sha256"),
                         "%s pulled sha256 != finalize_record "
                         "source_json_sha256" % cid)
                obj = _read_json(out_path, "config %s" % cid)
                _require(obj.get("config_id") == cid,
                         "config %s config_id field mismatch" % cid)
                _require(obj.get("backbone") == bb,
                         "config %s backbone field mismatch" % cid)
                _require(obj.get("salt") == salt,
                         "config %s salt field mismatch" % cid)
                _require(obj.get("pooling") == pooling,
                         "config %s pooling field mismatch" % cid)
                _require(obj.get("status") == "OK",
                         "config %s status not OK" % cid)
                _banner_ok(obj, "config %s" % cid)
                _require(obj.get("stamp") == STAMP,
                         "config %s stamp mismatch" % cid)
                _require(obj.get("task") == task_full,
                         "config %s task mismatch" % cid)
                _require(obj.get("protocol_sha256") == PROTOCOL_SHA256,
                         "config %s protocol_sha256 mismatch" % cid)
                rec(out_path, out_sha, "grid_config_result",
                    "finalize_record.final_json_sha256")
                rec(pulled_path, pulled_sha, "grid_config_result_pulled",
                    "finalize_record.source_json_sha256")
                grid[bb][pooling][salt] = {
                    "obj": obj,
                    "path": C.display_path(out_path),
                    "sha256": out_sha,
                    "config_id": cid,
                }
    return grid, records, anchors


def build_cells(grid):
    cells = []
    source_files = []
    for bb in BACKBONES:
        for pooling in POOLINGS:
            for salt in PARTITIONS:
                cfg = grid[bb][pooling][salt]
                source_files.append({
                    "config_id": cfg["config_id"],
                    "backbone": bb,
                    "pooling": pooling,
                    "salt": salt,
                    "path": cfg["path"],
                    "sha256": cfg["sha256"],
                })
            labels = ([SUPP_LABEL] if bb == SUPPLEMENTARY_BACKBONE
                      else ["pre-specified"])
            for arm in ARMS:
                metrics = {}
                for metric in METRICS:
                    suffix = "arms.%s.%s" % (arm, METRIC_SUFFIX[metric])
                    vals = []
                    sources = []
                    for salt in PARTITIONS:
                        cfg = grid[bb][pooling][salt]
                        obj = cfg["obj"]
                        if metric in ("sensitivity",
                                      "achieved_specificity"):
                            sens = dig(obj, "arms.%s.sensitivity_at_spec_0_90"
                                            % arm)
                            _require(sens.get("target_specificity") == 0.9
                                     and sens.get("threshold_percentile")
                                     == 90.0,
                                     "%s %s sensitivity rule mismatch"
                                     % (cfg["config_id"], arm))
                        v = _number(dig(obj, suffix),
                                    "%s %s" % (cfg["config_id"], suffix))
                        vals.append(v)
                        sources.append({
                            "path": cfg["path"],
                            "sha256": cfg["sha256"],
                            "json_path": suffix,
                            "value": v,
                        })
                    _require(len(vals) == len(PARTITIONS),
                             "partition count mismatch for %s %s %s"
                             % (bb, pooling, arm))
                    metrics[metric] = {
                        "mean": sum(vals) / len(vals),
                        "min": min(vals),
                        "max": max(vals),
                        "aggregation": "mean/min/max over p0-split-01..10",
                        "sources": sources,
                    }
                cells.append({
                    "cell_id": "%s__%s__%s" % (bb, pooling, arm),
                    "backbone": bb,
                    "backbone_label": BACKBONE_LABELS[bb],
                    "pooling": pooling,
                    "arm": arm,
                    "labels": labels,
                    "metrics": metrics,
                })
    return cells, source_files


def render_md(payload, inputs_manifest):
    L = []
    L += [
        "# Paper 0 -- per-arm secondary-metric table (p0-fix3)",
        "",
        "_Protocol: %s_" % PROTOCOL_BANNER,
        "",
        "_Banner: %s_" % BANNER,
        "",
        "_Stamp: %s_" % STAMP,
        "",
        "Task: `%s` | generated_utc: `%s` | protocol sha256: `%s`"
        % (payload["task"], payload["generated_utc"],
           payload["protocol_sha256"]),
        "",
        "## Definition",
        "",
        "Every backbone x pooling (4 x 2) x arm (A, B, C, A-restricted). Each "
        "number is the **mean** over the 10 pre-specified patient-level "
        "partitions `p0-split-01..10`; the bracketed values are the **min** "
        "and **max** across those 10 partitions. AUROC and AUPRC are on "
        "pooled out-of-fold patient scores; sensitivity is at target "
        "specificity 0.90 (90th-percentile threshold rule, protocol §4.2 "
        "item 6 and DEVIATIONS #1) with achieved specificity alongside; "
        "calibration slope is primary and intercept descriptive; AUPRC is "
        "reported with its prevalence baseline (`auprc_prevalence_baseline`).",
        "",
        "`b3-fold` is %s and is not used here. `dinov2cx11` is a "
        "supplementary backbone from the cx-11 pipeline, seen before the "
        "protocol (labelled `%s`)." % (SEEN_NOTE, SUPP_LABEL),
        "",
        "Computed from the verified per-config JSONs only (80 configs). Every "
        "value in `arm_metrics.json` is tagged with its 10 source files "
        "(`path`, `sha256`, `json_path`, `value`). The Source column gives "
        "the source-registry key; section "
        "\"Source files\" lists every file path and sha256 for each key.",
        "",
        "## Per-arm table (32 cells: 4 backbones x 2 poolings x 4 arms)",
        "",
        "| backbone | pooling | arm | labels | AUROC mean [min, max] | "
        "Sens@spec0.90 mean [min, max] | Achieved spec mean [min, max] | "
        "Cal slope mean [min, max] | Cal intercept mean [min, max] | "
        "AUPRC mean [min, max] | AUPRC baseline mean [min, max] | Source |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(m):
        return "%.4f [%.4f, %.4f]" % (m["mean"], m["min"], m["max"])

    for cell in payload["cells"]:
        mt = cell["metrics"]
        key = "S:%s__%s" % (cell["backbone"], cell["pooling"])
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (cell["backbone"], cell["pooling"], cell["arm"],
                    "; ".join(cell["labels"]),
                    fmt(mt["auroc"]), fmt(mt["sensitivity"]),
                    fmt(mt["achieved_specificity"]),
                    fmt(mt["calibration_slope"]),
                    fmt(mt["calibration_intercept"]), fmt(mt["auprc"]),
                    fmt(mt["auprc_prevalence_baseline"]), key))

    L += ["", "## Verification chain", "",
          "Pinned anchors (sha256 of each `finalize_record.json`; mismatch "
          "refuses):", ""]
    for task, a in sorted(inputs_manifest["anchors"].items()):
        L.append("- `%s`: `%s` (`%s`)" % (task, a["sha256"], a["path"]))
    L += ["",
          "`inputs_manifest.json` records `%d` verified input files (path, "
          "bytes, sha256, role, verification anchor)."
          % inputs_manifest["n_input_files"],
          "", "## Source files", ""]
    by_bb_pool = {}
    for sf in payload["source_files"]:
        by_bb_pool.setdefault((sf["backbone"], sf["pooling"]), []).append(sf)
    for bb in BACKBONES:
        for pooling in POOLINGS:
            L += ["### S:%s__%s" % (bb, pooling), ""]
            for sf in by_bb_pool[(bb, pooling)]:
                L.append("- `%s`: `%s` sha256 `%s`"
                         % (sf["config_id"], sf["path"], sf["sha256"]))
            L.append("")
    return "\n".join(L) + "\n"


def run(inputs_root, out_dir, pins_json=None):
    pins = T10.load_pins(pins_json)
    grid, records, anchors = load_grid_inputs(inputs_root, pins)
    cells, source_files = build_cells(grid)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = C.utc_now()
    payload = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": C.TASK_ID,
        "generated_utc": generated,
        "protocol_sha256": PROTOCOL_SHA256,
        "definition": {
            "partitions": list(PARTITIONS),
            "aggregation": "mean over p0-split-01..10, min and max across "
                           "partitions",
            "arms": list(ARMS),
            "backbones": list(BACKBONES),
            "backbones_protocol": list(PROTOCOL_BACKBONES),
            "backbone_supplementary": SUPPLEMENTARY_BACKBONE,
            "supplementary_label": SUPP_LABEL,
            "b3_fold": SEEN_NOTE,
            "metric_json_paths": {
                m: "arms.<arm>.%s" % METRIC_SUFFIX[m] for m in METRICS
            },
            "sensitivity_rule": "per outer fold: threshold = 90th percentile "
                                "of negative training-fold patients' inner-CV "
                                "OOF scores under the same arm and pooling; "
                                "predict positive iff score >= threshold",
        },
        "metric_names": list(METRICS),
        "cells": cells,
        "source_files": source_files,
        "pins": {k: pins[k] for k in sorted(pins)},
    }
    probs = T10.assert_aggregate_only(payload, max_list=1000)
    _require(not probs, "arm_metrics.json not aggregate-only: %s"
             % probs[:3])
    _require(len(cells) == len(BACKBONES) * len(POOLINGS) * len(ARMS),
             "cell count mismatch")
    _require(len(source_files) == len(BACKBONES) * len(POOLINGS)
             * len(PARTITIONS), "source file count mismatch")
    json_path = out_dir / "arm_metrics.json"
    C.write_json_atomic(json_path, payload)
    inputs_manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": C.TASK_ID,
        "generated_utc": generated,
        "pins": {k: pins[k] for k in sorted(pins)},
        "anchors": anchors,
        "n_input_files": len(records),
        "all_verified": True,
        "inputs": records,
    }
    probs = T10.assert_aggregate_only(inputs_manifest, max_list=1000)
    _require(not probs, "inputs_manifest not aggregate-only: %s"
             % probs[:3])
    C.write_json_atomic(out_dir / "inputs_manifest.json", inputs_manifest)
    md_path = out_dir / "arm_metrics.md"
    C.write_text_atomic(md_path, render_md(payload, inputs_manifest))
    summary = {
        "task": C.TASK_ID,
        "n_cells": len(cells),
        "n_source_files": len(source_files),
        "arm_metrics_json": {
            "path": C.display_path(json_path),
            "bytes": int(json_path.stat().st_size),
            "sha256": C.sha256_file(json_path),
        },
        "arm_metrics_md": {
            "path": C.display_path(md_path),
            "bytes": int(md_path.stat().st_size),
            "sha256": C.sha256_file(md_path),
        },
        "tool_versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix3 per-arm secondary-metric table")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix3")
    ap.add_argument("--pins-json", default=None)
    ap.add_argument("--token-scan", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        if args.token_scan:
            paths = [
                C.HERE,
                Path(args.out_dir),
            ]
            rep = C.token_scan(paths, args.out_dir)
            print("token_scan files_scanned=%d credential_hits=%d"
                  % (rep["files_scanned"], rep["credential_hits"]))
            return 0 if rep["credential_hits"] == 0 else 1
        summary = run(args.inputs_root, args.out_dir, args.pins_json)
        print("arm_metrics OK: cells=%d source_files=%d elapsed_s=%.3f"
              % (summary["n_cells"], summary["n_source_files"],
                 round(time.time() - t0, 3)))
        return 0
    except Fix3Error as exc:
        print("FIX3_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("FIX3_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
