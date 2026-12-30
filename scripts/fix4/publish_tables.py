#!/usr/bin/env python3
"""publish_tables.py -- Paper 0 fix4 publication tables (Mac, JSON only).

Paper 0, frozen protocol v1.0; pre-specified analysis
Stamp: RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Writes two publication markdown tables from the verified fix3/fix2 JSONs:
  runs/paper0/fix4/arm_metrics_pub.md
      the fix3 arm_metrics table without the internal EXPLORATORY banner,
      with a header line citing frozen protocol v1.0 and the source sha256.
  runs/paper0/fix4/mechanism_by_diagnosis_pub.md
      the fix2 by-diagnosis table with a corrected header defining the
      AUROC contrast and the mean-score contrast.

Every numeric cell is rendered at full float precision (Python repr, shortest
round-trip) and equals its source JSON value exactly. No number is changed.

CLI:
  python3 scripts/paper0/fix4/publish_tables.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix4
  python3 scripts/paper0/fix4/publish_tables.py --token-scan \
      --out-dir runs/paper0/fix4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import fix4_common as C

PROTOCOL_BANNER = C.PROTOCOL_BANNER
STAMP = C.STAMP
PROTOCOL_SHA256 = C.PROTOCOL_SHA256

ARM_METRICS_LABELS = (
    ("auroc", "AUROC"),
    ("sensitivity", "Sens@spec0.90"),
    ("achieved_specificity", "Achieved spec"),
    ("calibration_slope", "Cal slope"),
    ("calibration_intercept", "Cal intercept"),
    ("auprc", "AUPRC"),
    ("auprc_prevalence_baseline", "AUPRC baseline"),
)

MECH_COLS = (
    ("auc_pos_vs_removed_mean", "mean AUC pos vs removed"),
    ("auc_pos_vs_retained_mean", "mean AUC pos vs retained"),
    ("auc_contrast_of_means", "AUROC contrast"),
    ("mean_score_removed_mean", "mean score removed"),
    ("mean_score_retained_mean", "mean score retained"),
    ("score_contrast_of_means", "Mean-score contrast"),
)


class PublishError(RuntimeError):
    """Fail-closed error."""


def _require(cond, msg):
    if not cond:
        raise PublishError(msg)


def _read_json(path, label):
    p = Path(path)
    _require(p.is_file(), "missing input %s (%s)" % (label, C.display_path(p)))
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PublishError("unparseable input %s: %s" % (label, exc))


def _full(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    v = float(value)
    _require(math.isfinite(v), "%s is not finite" % what)
    return repr(v)


def _int(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    v = float(value)
    _require(math.isfinite(v) and v.is_integer(), "%s is not an integer"
             % what)
    return str(int(v))


def _md_esc(s):
    return str(s).replace("|", "\\|")


def render_arm_metrics_pub(arm, source_md_path, source_md_sha,
                           source_json_path, source_json_sha):
    _require(arm.get("protocol_sha256") == PROTOCOL_SHA256,
             "arm_metrics.json protocol_sha256 mismatch")
    _require(arm.get("protocol_banner") == PROTOCOL_BANNER,
             "arm_metrics.json protocol_banner mismatch")
    _require(arm.get("stamp") == STAMP, "arm_metrics.json stamp mismatch")
    cells = arm.get("cells")
    _require(isinstance(cells, list) and len(cells) == 32,
             "arm_metrics.json cells not 32")
    metric_names = list(arm.get("metric_names", []))
    _require(metric_names == [k for k, _ in ARM_METRICS_LABELS],
             "arm_metrics.json metric_names mismatch")

    L = [
        "# Paper 0 -- per-arm secondary-metric table (p0-fix4 publication)",
        "",
        "_Protocol: %s (protocol sha256 `%s`) | Source: `%s` sha256 `%s` "
        "| Source JSON: `%s` sha256 `%s`_"
        % (PROTOCOL_BANNER, PROTOCOL_SHA256,
           C.display_path(source_md_path), source_md_sha,
           C.display_path(source_json_path), source_json_sha),
        "",
        "_Stamp: %s_" % STAMP,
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
        "`b3-fold` is %s, excluded from this table and is not used here. "
        "`dinov2cx11` is a supplementary backbone from the cx-11 pipeline, "
        "%s (labelled `supplementary (seen-pipeline)`)."
        % (C.SEEN_BEFORE, C.SEEN_BEFORE),
        "",
        "Values are rendered from `arm_metrics.json` at full float precision "
        "(Python repr, shortest round-trip); every value equals its source "
        "JSON to full precision. Full per-value source tags and the 172-entry "
        "source-file registry are in `%s` and `%s`."
        % (C.display_path(source_md_path), C.display_path(source_json_path)),
        "",
        "## Per-arm table (32 cells: 4 backbones x 2 poolings x 4 arms)",
        "",
        "| backbone | pooling | arm | labels | AUROC mean [min, max] | "
        "Sens@spec0.90 mean [min, max] | Achieved spec mean [min, max] | "
        "Cal slope mean [min, max] | Cal intercept mean [min, max] | "
        "AUPRC mean [min, max] | AUPRC baseline mean [min, max] | Source |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(m, what):
        return "%s [%s, %s]" % (
            _full(m["mean"], what + ".mean"),
            _full(m["min"], what + ".min"),
            _full(m["max"], what + ".max"),
        )

    for cell in cells:
        mt = cell["metrics"]
        key = "S:%s__%s" % (cell["backbone"], cell["pooling"])
        what = cell["cell_id"]
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (cell["backbone"], cell["pooling"], cell["arm"],
                    "; ".join(cell["labels"]),
                    fmt(mt["auroc"], what + ".auroc"),
                    fmt(mt["sensitivity"], what + ".sensitivity"),
                    fmt(mt["achieved_specificity"],
                        what + ".achieved_specificity"),
                    fmt(mt["calibration_slope"],
                        what + ".calibration_slope"),
                    fmt(mt["calibration_intercept"],
                        what + ".calibration_intercept"),
                    fmt(mt["auprc"], what + ".auprc"),
                    fmt(mt["auprc_prevalence_baseline"],
                        what + ".auprc_prevalence_baseline"),
                    key))
    L.append("")
    return "\n".join(L) + "\n"


def render_mechanism_pub(tables, source_md_path, source_md_sha,
                         source_json_path, source_json_sha):
    _require(tables.get("protocol_sha256") == PROTOCOL_SHA256,
             "tables.json protocol_sha256 mismatch")
    _require(tables.get("protocol_banner") == PROTOCOL_BANNER,
             "tables.json protocol_banner mismatch")
    _require(tables.get("stamp") == STAMP, "tables.json stamp mismatch")
    mbd = tables.get("mechanism_by_negative_diagnosis")
    _require(isinstance(mbd, dict), "tables.json missing by-diagnosis table")
    rows = mbd.get("rows")
    _require(isinstance(rows, list) and len(rows) == 24,
             "tables.json by-diagnosis rows not 24")

    L = [
        "# Paper 0 -- removed-vs-retained contrast by negative diagnosis "
        "(p0-fix4 publication)",
        "",
        "_Protocol: %s (protocol sha256 `%s`) | Source: `%s` sha256 `%s` "
        "| Source JSON: `%s` sha256 `%s`_"
        % (PROTOCOL_BANNER, PROTOCOL_SHA256,
           C.display_path(source_md_path), source_md_sha,
           C.display_path(source_json_path), source_json_sha),
        "",
        "_Stamp: %s_" % STAMP,
        "",
        "## Removed-vs-retained contrast by negative diagnosis "
        "(ACK / NEV / SEK; mean over p0-split-01..10)",
        "",
        "Negative patient diagnosis = most frequent benign diagnostic among "
        "that patient's images (ties: lexicographically smallest). Each "
        "cell is the mean over the 10 pre-specified patient-level partitions "
        "`p0-split-01..10`.",
        "",
        "- AUROC contrast = AUC(positives vs removed) − AUC(positives vs "
        "retained). A positive value means the removed negatives are easier "
        "to separate from the positives.",
        "- Mean-score contrast = mean score(removed) − mean score(retained). "
        "A negative value means the removed negatives score lower.",
        "",
        "Values are rendered from `tables.json` at full float precision "
        "(Python repr, shortest round-trip); every value equals its source "
        "JSON to full precision. Per-value source tags (10 config JSONs per "
        "cell) are in `%s` and `%s`."
        % (C.display_path(source_md_path), C.display_path(source_json_path)),
        "",
        "| backbone | pooling | diagnosis | labels | n_removed | n_retained | "
        "mean AUC pos vs removed | mean AUC pos vs retained | AUROC contrast "
        "| mean score removed | mean score retained | Mean-score contrast "
        "| Source |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        what = "mechanism_by_negative_diagnosis %s %s %s" % (
            r["backbone"], r["pooling"], r["diagnosis"])
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
                 "%s | `%s` |"
                 % (r["backbone"], r["pooling"], r["diagnosis"],
                    ", ".join(r["labels"]),
                    _int(r["n_removed"]["value"], what + ".n_removed"),
                    _int(r["n_retained"]["value"], what + ".n_retained"),
                    _full(r["auc_pos_vs_removed_mean"]["value"],
                          what + ".auc_pos_vs_removed_mean"),
                    _full(r["auc_pos_vs_retained_mean"]["value"],
                          what + ".auc_pos_vs_retained_mean"),
                    _full(r["auc_contrast_of_means"]["value"],
                          what + ".auc_contrast_of_means"),
                    _full(r["mean_score_removed_mean"]["value"],
                          what + ".mean_score_removed_mean"),
                    _full(r["mean_score_retained_mean"]["value"],
                          what + ".mean_score_retained_mean"),
                    _full(r["score_contrast_of_means"]["value"],
                          what + ".score_contrast_of_means"),
                    r["registry_key"]))
    L.append("")
    return "\n".join(L) + "\n"


def run(inputs_root, out_dir):
    root = Path(inputs_root)
    protocol_path = C.MEDCV_ROOT / "paper0" / "PROTOCOL.md"
    _require(protocol_path.is_file(), "missing paper0/PROTOCOL.md")
    _require(C.sha256_file(protocol_path) == PROTOCOL_SHA256,
             "paper0/PROTOCOL.md sha256 != frozen protocol sha256")

    arm_md = root / "fix3" / "arm_metrics.md"
    arm_json = root / "fix3" / "arm_metrics.json"
    mech_md = root / "fix2" / "tables.md"
    mech_json = root / "fix2" / "tables.json"
    for p in (arm_md, arm_json, mech_md, mech_json):
        _require(p.is_file(), "missing source %s" % C.display_path(p))

    arm_json_sha = C.sha256_file(arm_json)
    arm_md_sha = C.sha256_file(arm_md)
    mech_json_sha = C.sha256_file(mech_json)
    mech_md_sha = C.sha256_file(mech_md)

    arm = _read_json(arm_json, "fix3 arm_metrics.json")
    mech = _read_json(mech_json, "fix2 tables.json")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = C.utc_now()

    arm_text = render_arm_metrics_pub(arm, arm_md, arm_md_sha,
                                      arm_json, arm_json_sha)
    mech_text = render_mechanism_pub(mech, mech_md, mech_md_sha,
                                     mech_json, mech_json_sha)

    arm_out = out_dir / "arm_metrics_pub.md"
    mech_out = out_dir / "mechanism_by_diagnosis_pub.md"
    C.write_text_atomic(arm_out, arm_text)
    C.write_text_atomic(mech_out, mech_text)

    manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "stamp": STAMP,
        "task": C.TASK_ID,
        "generated_utc": generated,
        "protocol_sha256": PROTOCOL_SHA256,
        "sources": {
            "arm_metrics_md": {
                "path": C.display_path(arm_md),
                "bytes": int(arm_md.stat().st_size),
                "sha256": arm_md_sha,
            },
            "arm_metrics_json": {
                "path": C.display_path(arm_json),
                "bytes": int(arm_json.stat().st_size),
                "sha256": arm_json_sha,
            },
            "mechanism_tables_md": {
                "path": C.display_path(mech_md),
                "bytes": int(mech_md.stat().st_size),
                "sha256": mech_md_sha,
            },
            "mechanism_tables_json": {
                "path": C.display_path(mech_json),
                "bytes": int(mech_json.stat().st_size),
                "sha256": mech_json_sha,
            },
        },
        "outputs": {
            "arm_metrics_pub_md": {
                "path": C.display_path(arm_out),
                "bytes": int(arm_out.stat().st_size),
                "sha256": C.sha256_file(arm_out),
                "n_cells": len(arm["cells"]),
            },
            "mechanism_by_diagnosis_pub_md": {
                "path": C.display_path(mech_out),
                "bytes": int(mech_out.stat().st_size),
                "sha256": C.sha256_file(mech_out),
                "n_rows": len(
                    mech["mechanism_by_negative_diagnosis"]["rows"]),
            },
        },
        "full_precision_repr": True,
    }
    C.write_json_atomic(out_dir / "pub_tables_manifest.json", manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix4 publication tables (JSON only)")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix4")
    ap.add_argument("--token-scan", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.token_scan:
            rep = C.token_scan([C.HERE, Path(args.out_dir)], args.out_dir)
            print("token_scan files_scanned=%d credential_hits=%d"
                  % (rep["files_scanned"], rep["credential_hits"]))
            return 0 if rep["credential_hits"] == 0 else 1
        manifest = run(args.inputs_root, args.out_dir)
        print("pub tables OK: arm_cells=%d mech_rows=%d"
              % (manifest["outputs"]["arm_metrics_pub_md"]["n_cells"],
                 manifest["outputs"]["mechanism_by_diagnosis_pub_md"]
                 ["n_rows"]))
        return 0
    except PublishError as exc:
        print("PUBLISH_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("PUBLISH_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
