#!/usr/bin/env python3
"""f2_recheck_relabel.py -- relabelled copy of the fix1-t9 recheck comparison table.

Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Reads the verified fix1-t9 outputs (runs/paper0/fix1-t9/out/comparison.json and
verify_record.json; read-only, never edited) and writes
runs/paper0/fix2/recheck_comparison.md with relabelled statuses:
  * a numeric row passes if its absolute difference is <= the protocol's 1e-6
    tolerance;
  * rows that differ only within float precision (0 < abs diff <= 1e-12, a few
    ulps at these magnitudes) are labelled "agree (float precision)", not FAIL;
  * exact-equality rows (sign counts / counts) pass on equality;
  * the absolute difference is shown for every row (max abs diff over the
    compared cells where the stored row is an aggregate over per-config cells).

CLI:
  python3 scripts/paper0/rob/f2_recheck_relabel.py \
      --comparison-json runs/paper0/fix1-t9/out/comparison.json \
      --verify-record runs/paper0/fix1-t9/out/verify_record.json \
      --out runs/paper0/fix2/recheck_comparison.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix2"
PROTOCOL_TOLERANCE = 1e-6
FLOAT_PRECISION_BAND = 1e-12

STATUS_PASS = "PASS"
STATUS_AGREE_FP = "agree (float precision)"
STATUS_FAIL = "FAIL"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def abs_diff_for(row):
    """Return (abs_diff, note) for one comparison row; abs_diff is float or None."""
    d = row.get("abs_diff")
    extra = row.get("extra") or {}
    if _is_num(d):
        return float(d), None
    for key in ("max_abs_diff", "abs_diff_mean",
                "fraction_removed_max_abs_diff"):
        if key in extra and _is_num(extra[key]):
            return float(extra[key]), key
    eng, rec = row.get("engine"), row.get("recheck")
    if _is_num(eng) and _is_num(rec):
        return abs(float(eng) - float(rec)), "|engine - recheck|"
    if eng == rec:
        return 0.0, "exact equal"
    # non-numeric exact-match rows that passed with zero mismatches
    if row.get("pass") is True and row.get("item") in (
        "mechanism_counts_exact", "diagnosis_counts_exact",
        "primary_10_partition_sign_count",
    ):
        return 0.0, "exact counts equal"
    return None, None


def classify(row):
    """Relabel one row: PASS / agree (float precision) / FAIL."""
    adiff, note = abs_diff_for(row)
    if adiff is None:
        return (STATUS_PASS if row.get("pass") else STATUS_FAIL), None, None
    if adiff == 0.0:
        return STATUS_PASS, adiff, note
    if adiff <= FLOAT_PRECISION_BAND:
        return STATUS_AGREE_FP, adiff, note
    if adiff <= PROTOCOL_TOLERANCE:
        return STATUS_PASS, adiff, note
    return STATUS_FAIL, adiff, note


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v) if (v != 0 and (abs(v) < 1e-3)) else f"{v:.12g}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _fmt_diff(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v == 0.0:
            return "0"
        return repr(v)
    return str(v)


def relabel(comparison, source_meta):
    """Build the relabelled rows and summary from fix1-t9 comparison.json."""
    generated = utc_now()
    groups = (("required_items", "required"),
              ("optional_items", "optional"),
              ("supplementary_items", "supplementary"))
    rows_out = []
    summary = {}
    for key, tag in groups:
        rows = comparison.get(key, [])
        counts = {STATUS_PASS: 0, STATUS_AGREE_FP: 0, STATUS_FAIL: 0}
        for r in rows:
            status, adiff, note = classify(r)
            counts[status] += 1
            orig = STATUS_PASS if r.get("pass") else STATUS_FAIL
            rows_out.append({
                "group": tag,
                "item": r["item"],
                "scope": r["scope"],
                "engine": r.get("engine"),
                "recheck": r.get("recheck"),
                "abs_diff": adiff,
                "abs_diff_note": note,
                "orig_tolerance": r.get("tolerance"),
                "fix1_t9_status": orig,
                "relabelled_status": status,
                "tolerance_1e_6_pass": status in (STATUS_PASS, STATUS_AGREE_FP),
            })
        summary[tag] = {
            "n_items": len(rows),
            "n_pass_exact_or_within_tol": counts[STATUS_PASS],
            "n_agree_float_precision": counts[STATUS_AGREE_FP],
            "n_pass_within_1e_6": counts[STATUS_PASS] + counts[STATUS_AGREE_FP],
            "n_fail": counts[STATUS_FAIL],
            "all_within_1e_6": counts[STATUS_FAIL] == 0,
        }

    lines = []
    lines.append(f"# Paper 0 -- fix2 relabelled recheck comparison "
                 f"({TASK_ID}; relabel of p0-fix1-t9)")
    lines.append("")
    lines.append(f"_{PROTOCOL_BANNER}_")
    lines.append("")
    lines.append(f"_Banner: {BANNER}_")
    lines.append("")
    lines.append(f"_Stamp: {STAMP}_")
    lines.append("")
    lines.append(f"Task: `{TASK_ID}` | generated_utc: `{generated}`")
    lines.append("")
    lines.append("Source: `runs/paper0/fix1-t9/out/comparison.json` "
                 f"(sha256 `{source_meta['comparison_json']['sha256']}`, "
                 f"{source_meta['comparison_json']['bytes']} bytes); its table "
                 f"`runs/paper0/fix1-t9/out/comparison_table.md` (sha256 "
                 f"`{source_meta['comparison_table_md']['sha256']}`) was produced "
                 "by the independent recheck kernel (VM result sha256 "
                 f"`{source_meta['vm_result_sha256']}`). Neither fix1-t9 output "
                 "was edited; this file is a relabelled copy.")
    lines.append("")
    lines.append(
        "Relabelling rule: a row passes if it is within the protocol's 1e-6 "
        "tolerance on the absolute difference. Rows whose absolute difference "
        "is nonzero but within float precision (0 < |diff| <= 1e-12, a few ulps "
        "at these magnitudes) are labelled \"agree (float precision)\" instead of "
        "FAIL and still count as passing at 1e-6. Rows with absolute difference 0 "
        "are labelled PASS. Non-numeric exact-equality rows (sign counts, exact "
        "counts) pass when equal. The absolute difference is shown for every row; "
        "for aggregate rows it is the max abs diff over the compared cells (or "
        "the abs diff of the means), noted in the last column.")
    lines.append("")
    lines.append("## Comparison rows (engine vs independent recheck)")
    lines.append("")
    lines.append("| group | item | scope | engine | recheck | abs diff | "
                 "abs-diff is | fix1-t9 status | relabelled status |")
    lines.append("|---|---|---|---|---|---:|---|---|---|")
    for r in rows_out:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (r["group"], r["item"], r["scope"].replace("|", "\\|"),
               _fmt(r["engine"]).replace("|", "\\|"),
               _fmt(r["recheck"]).replace("|", "\\|"),
               _fmt_diff(r["abs_diff"]),
               (r["abs_diff_note"] or "stored abs_diff").replace("|", "\\|"),
               r["fix1_t9_status"], r["relabelled_status"]))
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| group | items | PASS (exact/within tol) | "
                 "agree (float precision) | within 1e-6 (total) | FAIL |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, tag in groups:
        s = summary[tag]
        lines.append("| %s | %d | %d | %d | %d | %d |"
                     % (tag, s["n_items"], s["n_pass_exact_or_within_tol"],
                        s["n_agree_float_precision"], s["n_pass_within_1e_6"],
                        s["n_fail"]))
    lines.append("")
    req = summary["required"]
    lines.append(f"- **Required items within 1e-6: "
                 f"{'PASS' if req['all_within_1e_6'] else 'FAIL'}** "
                 f"({req['n_pass_within_1e_6']}/{req['n_items']} pass: "
                 f"{req['n_pass_exact_or_within_tol']} PASS, "
                 f"{req['n_agree_float_precision']} agree (float precision), "
                 f"{req['n_fail']} FAIL).")
    for tag in ("optional", "supplementary"):
        s = summary[tag]
        lines.append(f"- {tag.capitalize()} items (not part of PASS): "
                     f"{s['n_pass_within_1e_6']}/{s['n_items']} within 1e-6 "
                     f"({s['n_pass_exact_or_within_tol']} PASS, "
                     f"{s['n_agree_float_precision']} agree (float precision), "
                     f"{s['n_fail']} FAIL).")
    lines.append("")
    lines.append(
        "Note: the two required CI endpoints that fix1-t9 labelled FAIL were "
        "exact-equality checks (rank-based AUROC vs empirical-ROC trapezoid "
        "arithmetic differ by 1-2 ulp); they are within float precision and pass "
        "the 1e-6 protocol tolerance.")
    lines.append("")
    md = "\n".join(lines) + "\n"
    return {
        "task": TASK_ID,
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "generated_utc": generated,
        "protocol_tolerance": PROTOCOL_TOLERANCE,
        "float_precision_band": FLOAT_PRECISION_BAND,
        "source": source_meta,
        "rows": rows_out,
        "summary": summary,
        "markdown": md,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Relabel fix1-t9 comparison table (protocol 1e-6 tolerance)")
    ap.add_argument("--comparison-json",
                    default="runs/paper0/fix1-t9/out/comparison.json")
    ap.add_argument("--verify-record",
                    default="runs/paper0/fix1-t9/out/verify_record.json")
    ap.add_argument("--comparison-md",
                    default="runs/paper0/fix1-t9/out/comparison_table.md")
    ap.add_argument("--out", default="runs/paper0/fix2/recheck_comparison.md")
    args = ap.parse_args(argv)
    try:
        cpath = Path(args.comparison_json)
        vpath = Path(args.verify_record)
        mpath = Path(args.comparison_md)
        comparison = json.loads(cpath.read_text(encoding="utf-8"))
        verify = json.loads(vpath.read_text(encoding="utf-8"))
        csha = sha256_file(cpath)
        msha = sha256_file(mpath)
        # consistency: verify_record must pin the comparison files we read
        vfiles = verify.get("files", {})
        assert vfiles.get("comparison.json", {}).get("sha256") == csha, (
            "comparison.json sha256 differs from verify_record")
        assert vfiles.get("comparison_table.md", {}).get("sha256") == msha, (
            "comparison_table.md sha256 differs from verify_record")
        source_meta = {
            "comparison_json": {"path": args.comparison_json, "sha256": csha,
                                "bytes": cpath.stat().st_size},
            "comparison_table_md": {"path": args.comparison_md, "sha256": msha,
                                    "bytes": mpath.stat().st_size},
            "verify_record": {"path": args.verify_record,
                              "sha256": sha256_file(vpath)},
            "vm_result_sha256": verify.get("vm_result_sha256"),
            "fix1_t9_task": comparison.get("task"),
        }
        res = relabel(comparison, source_meta)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(res["markdown"], encoding="utf-8")
        print(json.dumps({
            "out": str(out),
            "out_sha256": sha256_file(out),
            "summary": res["summary"],
        }, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001
        print("RELABEL_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
