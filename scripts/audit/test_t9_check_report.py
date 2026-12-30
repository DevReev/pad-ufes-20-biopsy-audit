#!/usr/bin/env python3
"""Synthetic-fixture tests for t9_check_report.py (no real data, no network)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t9_check_report as mod

BANNER = mod.BANNER
STAMP = mod.STAMP

QUOTE = (
    "Freeze before data: file mtime 18:00:40Z; mirror start 18:09:46Z; first scoring 19:49:07Z. "
    "Defect (non-blocking): JSON `frozen_utc` says 18:10:00Z (after mirror push) — inaccurate; "
    "do not edit the frozen file; correct in prose."
)
OVERRUN = (
    "GPU 1.7017 KG-h (v1 1.0136 failed at publish guard + v2 0.6881); "
    "cap raise recorded after the runs (process note, honestly booked)."
)


def _digest(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _synthetic_results():
    off = _digest("official-archive")
    meta = _digest("metadata")
    ckpt = _digest("checkpoint")
    src = _digest("source-report")
    results = {
        "t1": {
            "banner": BANNER, "stamp": STAMP, "metadata_csv_identical": True,
            "official_download_possible": False, "identical": False,
            "fallback": {"image_sha256_compared": False},
            "official_api_sha256": off, "official_api_bytes": 3593344681,
            "n_images_mirror": 2298, "wall_cap_s": 468.0,
        },
        "t2": {
            "banner": BANNER, "stamp": STAMP, "metadata_sha256": meta,
            "cx11_counts_match": True, "n_images": 2298, "n_patients": 1373,
            "n_biopsied_images": 1342,
        },
        "t3": {
            "banner": BANNER, "stamp": STAMP, "comparator_matches": True,
            "n_unique_lesion_id_strings": 1641,
        },
        "t4": {
            "banner": BANNER, "stamp": STAMP, "phash_hamming_max": 8,
            "exact": {"n_groups": 15, "n_groups_crossing_outer_folds": 0},
            "near": {"n_groups": 26, "n_groups_crossing_outer_folds": 8,
                     "n_images_in_cross_fold_groups": 32},
        },
        "t5": {
            "banner": BANNER, "stamp": STAMP, "duplicate_claimed_clean": False,
            "duplicate_clean_requirement_pass": False,
            "n_patients_crossing_outer_folds": 0,
            "duplicate_near_groups_crossing_outer_folds": 8,
        },
        "t6": {
            "banner": BANNER, "stamp": STAMP, "checkpoint_sha256": ckpt,
            "arms_used_clean_embed": True, "degraded_vector_recomputed_match": True,
            "n_degraded": 1166, "n_rows_clean_seen_equal": 1132,
            "n_rows_clean_seen_differ": 1166,
        },
        "t7": {
            "banner": BANNER, "stamp": STAMP,
            "arms": {"A": {"auroc": 0.8892051385841199}},
        },
        "t8": {
            "banner": BANNER, "stamp": BANNER, "found": True,
            "source_sha256": src, "verbatim_quote": QUOTE,
            "compute_overrun_quote": OVERRUN, "compute_cpu_h": 0.0,
        },
    }
    comparison = {
        "banner": BANNER, "stamp": STAMP, "all_auroc_within_0.001": True,
        "cause_of_every_difference": {"n_differences": 0, "differences": [], "by_location": {}},
    }
    return results, comparison


def _build_report(hashes, results):
    off = results["t1"]["official_api_sha256"]
    meta = results["t2"]["metadata_sha256"]
    ckpt = results["t6"]["checkpoint_sha256"]
    return f"""# Synthetic Paper 0 audit report

Banner: {BANNER}
Stamp: {STAMP}
Date: 2026-12-20 (UTC)
Source goal: runs/tasks/p0-impl-audit.md

## 1. Identification
Synthetic fixture.

## 2. Verdict / headline summary
### 2.1 Behaviour 1 — Mirror provenance
- Observed: n_images_mirror 2298, wall_cap_s 468.0
- Result: `runs/paper0/audit/t1/out/p0t1_result.json` (sha256 `{hashes['t1']}`)

### 2.2 Behaviour 2 — Target and cohort
- Observed: n_images 2298, n_patients 1373, n_biopsied_images 1342
- Derived: 956 = 2298 - 1342 (derivation rule: t2 n_images - n_biopsied_images)
- Result: `runs/paper0/audit/t2/out/p0t2_result.json` (sha256 `{hashes['t2']}`)

### 2.3 Behaviour 3 — Grouping and repeated identifiers
- Observed: n_unique_lesion_id_strings 1641
- Result: `runs/paper0/audit/t3/out/p0t3_result.json` (sha256 `{hashes['t3']}`)

### 2.4 Behaviour 4 — Duplicates
- Observed: phash_hamming_max 8, n_groups 15, n_groups_crossing_outer_folds 8, n_images_in_cross_fold_groups 32
- Result: `runs/paper0/audit/t4/out/p0t4_result.json` (sha256 `{hashes['t4']}`)

### 2.5 Behaviour 5 — Fold leakage
- Observed: n_patients_crossing_outer_folds 0, duplicate_near_groups_crossing_outer_folds 8
- Result: `runs/paper0/audit/t5/out/p0t5_result.json` (sha256 `{hashes['t5']}`)

### 2.6 Behaviour 6 — Feature checkpoint
- Observed: n_degraded 1166, n_rows_clean_seen_equal 1132, n_rows_clean_seen_differ 1166
- Result: `runs/paper0/audit/t6/out/p0t6_result.json` (sha256 `{hashes['t6']}`)

### 2.7 Behaviour 7 — Independent recheck
- Observed: auroc 0.8892051385841199
- Result: `runs/paper0/audit/t7/out/p0t7_result.json` (sha256 `{hashes['t7']}`)

### 2.8 Behaviour 8 — Timing note
- Observed: found true, compute_cpu_h 0.0
- Result: `runs/paper0/audit/t8/timing_note.json` (sha256 `{hashes['t8']}`)

## 3. Discrepancies and causes
Tolerance 0.001 on AUROC against cx11_result.json; cause_of_every_difference n_differences 0 (none).
t2 cx11_counts_mismatches none; t3 comparator_mismatches none.
t1 fallback reason measured_projection_exceeds_wall_cap.
t4 threshold phash_hamming_max 8, Hamming distance ≤ 8.
t5 duplicate_claimed_clean false.
t6 degraded_0_equal 1132.
Quote: {QUOTE}
Overrun: {OVERRUN}
Claims: identical=false; metadata_csv_identical=true; official_download_possible=false; image_sha256_compared=false; cx11_counts_match=true; comparator_matches=true; phash_hamming_max=8; duplicate_claimed_clean=false; duplicate_clean_requirement_pass=false; arms_used_clean_embed=true; degraded_vector_recomputed_match=true; all_auroc_within_0.001=true; found=true.

## 4. Data manifest
- PAD-UFES-20; DOI 10.17632/zr7vgbcyr2.1; CC BY 4.0 (paper0/ETHICS.md, tx-b3-1).
- Official archive URL https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1; size 3,593,344,681 B; reported sha256 `{off}`.
- Metadata sha256 `{meta}`.
- Features checkpoint sha256 `{ckpt}`.
- Split rule `int(sha256('b3-fold|'+patient_id),16) % 5`; unit patient.
- Mirror ref wed4-b3-pad20-mirror; data never on the Mac.

## 5. Checks and hygiene
- 0 credential hits across touched files.
- colab sessions empty: No active sessions found on server.
- runs/paper0/audit folder under 200 MB (< 200 MB).
- t1: 21 passed
- t2: 18 passed
- t3: 28 passed
- t4: 18 passed
- t5: 19 passed
- t6: 17 passed
- t7: 25 passed
- t8: 4 passed
- Banner {BANNER} and stamp {STAMP} present.

## 6. Compute booked
| unit | push start | terminal | in-kernel | cap | outcome |
|---|---|---|---|---|---|
| t1 v21 | 2026-12-20T12:18:52Z | 2026-12-20T12:22:05Z | 1.1 s | 0.13 CPU-h | ERROR |
| t2 | 2026-12-20T12:30:12Z | 2026-12-20T12:33:31Z | 0.5 s | 0.02 CPU-h | COMPLETE |
| t3 | 2026-12-20T12:48:42Z | 2026-12-20T12:52:04Z | 0.85 s | 0.02 CPU-h | COMPLETE |
| t4 | 2026-12-20T12:31:58Z | 2026-12-20T12:35:22Z | 75.73 s | 0.06 CPU-h | COMPLETE |
| t5 | 2026-12-20T12:57:20Z | 2026-12-20T12:58:20Z | 0.85 s | 0.02 CPU-h | COMPLETE |
| t6 | 2026-12-20T12:58:34Z | 2026-12-20T13:01:47Z | 1.34 s | 0.02 CPU-h | COMPLETE |
| t7 | 2026-12-20T12:21:11Z | 2026-12-20T12:24:20Z | 70.52 s | 0.21 CPU-h | COMPLETE |
| t8 | Mac-only | 2026-12-20T12:16:27Z | 0.000 CPU-h | none | Mac-only 0 |
| t9 | Mac-only | 2026-12-20T12:16:27Z | 0.000 CPU-h | none | Mac-only 0 |
State: runs/sessions.jsonl, STATUS.md, decisions and paper0/ untouched.

## 7. Acceptance matrix
### t1 — mirror provenance
| item | observed | status |
|---|---|---|
| metadata identical | true | PASS |
| image equality | fallback | NOT RUN |
| no per-unit rows/ids emitted | 0 | PASS |

### t2 — target and cohort
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |

### t3 — grouping
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |

### t4 — duplicates
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |

### t5 — fold leakage
| item | observed | status |
|---|---|---|
| crossing | 0 | PASS |
| duplicate cross-fold groups 0 | near 8 | FAIL |
| no per-unit rows/ids emitted | 0 | PASS |

### t6 — feature checkpoint
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |

### t7 — independent recheck
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |

### t8 — timing note
| item | observed | status |
|---|---|---|
| all | ok | PASS |
| no per-unit rows/ids emitted | 0 | PASS |
"""


def build_tree(tmp_path: Path, report_mutate=None, result_mutate=None):
    results, comparison = _synthetic_results()
    if result_mutate is not None:
        result_mutate(results, comparison)
    hashes = {}
    for tname, rel in mod.RESULT_RELPATHS.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results[tname], indent=2, sort_keys=True), encoding="utf-8")
        hashes[tname] = mod.sha256_file(p)
    comp = tmp_path / mod.T7_COMPARISON_REL
    comp.parent.mkdir(parents=True, exist_ok=True)
    comp.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")
    report_path = tmp_path / mod.REPORT_REL
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = _build_report(hashes, results)
    if report_mutate is not None:
        text = report_mutate(text)
    report_path.write_text(text, encoding="utf-8")
    return tmp_path, report_path


def _run(tmp_path, report_path, extra_files=None):
    if extra_files is None:
        extra_files = [report_path]
    return mod.run_checks(tmp_path, report_path, extra_files=extra_files)


def test_synthetic_full_pass(tmp_path):
    root, report = build_tree(tmp_path)
    res = _run(root, report)
    assert res["all_checks_true"] is True, res["failed_checks"]
    assert res["n_failed"] == 0
    assert res["summary_numbers_checked"] > 0
    assert res["derived_differences_checked"] == 1
    assert res["banned_id_violations"] == []
    assert res["token_hits"] == []


def test_missing_banner_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace(BANNER, "NO BANNER"))
    res = _run(root, report)
    assert res["checks"]["banner_present"] is False
    assert res["all_checks_true"] is False


def test_missing_stamp_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace(STAMP, "NO STAMP"))
    res = _run(root, report)
    assert res["checks"]["stamp_present"] is False


def test_missing_behaviour_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("### 2.8 Behaviour 8 — Timing note", "### 2.8 Other"))
    res = _run(root, report)
    assert res["checks"]["eight_behaviours_present"] is False


def test_missing_manifest_field_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("CC BY 4.0", "unknown"))
    res = _run(root, report)
    assert res["checks"]["data_manifest_fields_present"] is False


def test_tampered_summary_number_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("n_images_mirror 2298", "n_images_mirror 9999", 1))
    res = _run(root, report)
    assert res["checks"]["summary_numbers_trace"] is False
    assert "9999" in res["summary_numbers_unmatched"]


def test_rounded_summary_number_traces(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("0.8892051385841199", "0.889", 1))
    res = _run(root, report)
    assert res["checks"]["summary_numbers_trace"] is True


def test_bad_derived_difference_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("956 = 2298 - 1342", "999 = 2298 - 1342", 1))
    res = _run(root, report)
    assert res["checks"]["derived_differences_valid"] is False
    assert res["derived_differences_bad"]


def test_derived_rule_required(tmp_path):
    root, report = build_tree(
        tmp_path,
        report_mutate=lambda t: t.replace("(derivation rule: t2 n_images - n_biopsied_images)", "(derivation rule: )", 1),
    )
    res = _run(root, report)
    assert res["checks"]["derived_differences_valid"] is False


def test_missing_recorded_sha_fails(tmp_path):
    results, _ = _synthetic_results()
    h2 = None

    def mutate(t):
        # remove the t2 result sha256 from the report by rewriting the Result line
        lines = []
        for line in t.splitlines():
            if "runs/paper0/audit/t2/out/p0t2_result.json" in line:
                line = "- Result: `runs/paper0/audit/t2/out/p0t2_result.json`"
            lines.append(line)
        return "\n".join(lines) + "\n"

    root, report = build_tree(tmp_path, report_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["result_sha256_recorded"] is False


def test_missing_result_file_fails(tmp_path):
    root, report = build_tree(tmp_path)
    (root / mod.RESULT_RELPATHS["t4"]).unlink()
    res = _run(root, report)
    assert res["checks"]["all_result_files_exist"] is False


def test_banned_key_in_result_fails(tmp_path):
    def mutate(results, comparison):
        results["t3"]["patient_id"] = "x"
    root, report = build_tree(tmp_path, result_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_results"] is False


def test_banned_pat_pattern_in_result_fails(tmp_path):
    def mutate(results, comparison):
        results["t3"]["note"] = "PAT_" + "12345"
    root, report = build_tree(tmp_path, result_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_results"] is False


def test_long_list_in_result_fails(tmp_path):
    def mutate(results, comparison):
        results["t3"]["rows"] = list(range(101))
    root, report = build_tree(tmp_path, result_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_results"] is False


def test_pat_pattern_in_report_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t + "\nPAT_" + "0001\n")
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_report"] is False


def test_banned_table_column_in_report_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t + "\n| patient_id | x |\n")
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_report"] is False


def test_split_rule_text_allowed_in_report(tmp_path):
    root, report = build_tree(tmp_path)
    res = _run(root, report)
    assert res["checks"]["no_banned_ids_in_report"] is True


def test_token_shaped_string_in_extra_file_fails(tmp_path):
    root, report = build_tree(tmp_path)
    tok_file = tmp_path / "synthetic_extra.txt"
    tok_file.write_text("value = " + "hf_" + "A" * 12 + "\n", encoding="utf-8")
    res = _run(root, report, extra_files=[report, tok_file])
    assert res["checks"]["token_scan_zero_credential_hits"] is False


def test_hex40_in_report_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t + "\n" + "a" * 40 + "\n")
    res = _run(root, report)
    assert res["checks"]["token_scan_zero_credential_hits"] is False


def test_unknown_hex64_in_report_fails(tmp_path):
    unknown = _digest("not-a-result-digest")
    root, report = build_tree(tmp_path, report_mutate=lambda t: t + f"\n{unknown}\n")
    res = _run(root, report)
    assert res["checks"]["report_hex64_all_known_digests"] is False


def test_claims_mismatch_fails(tmp_path):
    def mutate(results, comparison):
        results["t5"]["duplicate_claimed_clean"] = True
    root, report = build_tree(tmp_path, result_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["claims_consistent"] is False


def test_missing_t5_fail_note_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("| duplicate cross-fold groups 0 | near 8 | FAIL |", "| duplicate cross-fold groups 0 | near 8 | PASS |"))
    res = _run(root, report)
    assert res["checks"]["acceptance_t5_fail_noted"] is False


def test_missing_t1_not_run_fails(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("| image equality | fallback | NOT RUN |", "| image equality | fallback | PASS |"))
    res = _run(root, report)
    assert res["checks"]["acceptance_t1_not_run_noted"] is False


def test_t8_quote_must_be_exact_substring(tmp_path):
    def mutate(results, comparison):
        results["t8"]["verbatim_quote"] = QUOTE + " EXTRA"
    root, report = build_tree(tmp_path, result_mutate=mutate)
    res = _run(root, report)
    assert res["checks"]["t8_quotes_exact"] is False


def test_test_count_line_required(tmp_path):
    root, report = build_tree(tmp_path, report_mutate=lambda t: t.replace("- t4: 18 passed", "- t4: 17 passed"))
    res = _run(root, report)
    assert res["checks"]["hygiene_test_counts"] is False


def test_check_json_written_and_all_true(tmp_path):
    root, report = build_tree(tmp_path)
    out = tmp_path / "runs/paper0/audit/t9/check.json"
    rc = mod.main(["--root", str(root), "--report", str(report), "--out", "runs/paper0/audit/t9/check.json"])
    assert rc == 0
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["all_checks_true"] is True
    assert data["n_failed"] == 0
    assert all(data["checks"].values())
