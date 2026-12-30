#!/usr/bin/env python3
"""t9_check_report.py -- read-only checker for the Paper 0 audit report.

EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Parses `runs/reports/p0-impl-audit.md` and the p0-audit-t1..t8 aggregate result
JSONs, asserts the report structure, banner/stamp, data-manifest fields,
number traceability (every number quoted in the summary section appears in a
tN result JSON, or is a derived difference with its rule stated), zero banned
per-unit id keys/patterns, recorded result sha256s, token-shaped strings, and
writes `runs/paper0/audit/t9/check.json`. Read-only except for that output;
no network, no data, no Kaggle or Colab call, Mac-local 0 compute.

Banned per-unit id scan definition (honest scope): JSON keys named exactly
`patient_id`, `img_key`, `lesion_id` or `img_id`; strings matching the image
name pattern `PAT_<...>`; JSON lists longer than 100 items. Aggregate statistic
names that merely contain those substrings (e.g. `n_unique_img_ids`,
`n_lesion_ids_under_multiple_patients`) and the fixed split-rule text
`int(sha256('b3-fold|'+patient_id),16) % 5` are not per-unit identifiers and
are allowed. The report may not contain a banned key as a table column or a
`"key":` assignment, nor any `PAT_` pattern.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK = "p0-audit-t9"

REPORT_REL = "runs/reports/p0-impl-audit.md"
RESULT_RELPATHS = {
    "t1": "runs/paper0/audit/t1/out/p0t1_result.json",
    "t2": "runs/paper0/audit/t2/out/p0t2_result.json",
    "t3": "runs/paper0/audit/t3/out/p0t3_result.json",
    "t4": "runs/paper0/audit/t4/out/p0t4_result.json",
    "t5": "runs/paper0/audit/t5/out/p0t5_result.json",
    "t6": "runs/paper0/audit/t6/out/p0t6_result.json",
    "t7": "runs/paper0/audit/t7/out/p0t7_result.json",
    "t8": "runs/paper0/audit/t8/timing_note.json",
}
T7_COMPARISON_REL = "runs/paper0/audit/t7/comparison.json"

BEHAVIOURS = [
    (1, "Mirror provenance"),
    (2, "Target and cohort"),
    (3, "Grouping and repeated identifiers"),
    (4, "Duplicates"),
    (5, "Fold leakage"),
    (6, "Feature checkpoint"),
    (7, "Independent recheck"),
    (8, "Timing note"),
]

BANNED_KEYS = {"patient_id", "img_key", "lesion_id", "img_id"}
PAT_ID_RE = re.compile(r"\bPAT_[A-Za-z0-9_]+")
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
)
HEX64_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{64}(?![0-9a-fA-F])")
UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{8,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_]{8,}"),
    "sk_prefix": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
    "ghp_prefix": re.compile(r"gh[pousr]_[A-Za-z0-9]{8,}"),
    "github_pat": re.compile(r"github_pat_[A-Za-z0-9_]{8,}"),
    "aws_akia": re.compile(r"AKIA[0-9A-Z]{12,}"),
    "pem_private": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "wandb_prefix": re.compile(r"wandb_v1_[A-Za-z0-9_]{8,}"),
    "slack_token": re.compile(r"xox[abprs]-[A-Za-z0-9-]{8,}"),
    "google_api": re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40}(?![0-9a-fA-F])"),
    "bearer_header": re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}"),
}

EXPECTED_TEST_COUNTS = {
    "t1": 21,
    "t2": 18,
    "t3": 28,
    "t4": 18,
    "t5": 19,
    "t6": 17,
    "t7": 25,
    "t8": 4,
}

CLAIMS = [
    ("t1", ["identical"], False, "identical=false"),
    ("t1", ["metadata_csv_identical"], True, "metadata_csv_identical=true"),
    ("t1", ["official_download_possible"], False, "official_download_possible=false"),
    ("t1", ["fallback", "image_sha256_compared"], False, "image_sha256_compared=false"),
    ("t2", ["cx11_counts_match"], True, "cx11_counts_match=true"),
    ("t3", ["comparator_matches"], True, "comparator_matches=true"),
    ("t4", ["phash_hamming_max"], 8, "phash_hamming_max=8"),
    ("t5", ["duplicate_claimed_clean"], False, "duplicate_claimed_clean=false"),
    ("t5", ["duplicate_clean_requirement_pass"], False, "duplicate_clean_requirement_pass=false"),
    ("t6", ["arms_used_clean_embed"], True, "arms_used_clean_embed=true"),
    ("t6", ["degraded_vector_recomputed_match"], True, "degraded_vector_recomputed_match=true"),
    ("t7comp", ["all_auroc_within_0.001"], True, "all_auroc_within_0.001=true"),
    ("t8", ["found"], True, "found=true"),
]

MANIFEST_LITERALS = [
    "PAD-UFES-20",
    "10.17632/zr7vgbcyr2.1",
    "CC BY 4.0",
    "paper0/ETHICS.md",
    "tx-b3-1",
    "https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1",
    "3,593,344,681",
    "int(sha256('b3-fold|'+patient_id),16) % 5",
    "wed4-b3-pad20-mirror",
    "never on the Mac",
]

DISCREPANCY_MARKERS = [
    r"0\.001",
    r"cx11_result\.json",
    r"cause_of_every_difference",
    r"n_differences",
    r"cx11_counts_mismatches",
    r"comparator_mismatches",
    r"measured_projection_exceeds_wall_cap",
    r"phash_hamming_max",
    r"Hamming distance (≤|<=) 8",
    r"duplicate_claimed_clean",
    r"degraded_0_equal",
    r"18:10:00Z",
    r"do not edit the frozen file",
    r"(?i)\bnone\b",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_path(obj, keys):
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def iter_numbers(obj):
    out = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(iter_numbers(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(iter_numbers(v))
    return out


def iter_strings(obj):
    out = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(k)
            out.extend(iter_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(iter_strings(v))
    return out


def json_banned_violations(obj, where="", path=""):
    violations = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in BANNED_KEYS:
                violations.append(f"{where}{path}.{k}: banned per-unit key")
            violations.extend(json_banned_violations(v, where, f"{path}.{k}"))
    elif isinstance(obj, list):
        if len(obj) > 100:
            violations.append(f"{where}{path}: long list ({len(obj)} > 100)")
        for i, v in enumerate(obj):
            violations.extend(json_banned_violations(v, where, f"{path}[{i}]"))
    elif isinstance(obj, str):
        m = PAT_ID_RE.search(obj)
        if m:
            violations.append(f"{where}{path}: PAT_ image-name pattern")
    return violations


def report_banned_violations(text: str):
    violations = []
    for m in PAT_ID_RE.finditer(text):
        violations.append(f"PAT_ image-name pattern at offset {m.start()}")
    for line_no, line in enumerate(text.splitlines(), 1):
        for key in BANNED_KEYS:
            if re.match(rf"^\s*\|\s*{key}\s*\|", line):
                violations.append(f"line {line_no}: banned table column {key}")
            if re.search(rf"[\"']{key}[\"']\s*:", line):
                violations.append(f"line {line_no}: banned JSON-style key {key}")
        if len([t for t in line.split(",") if t.strip()]) > 100:
            violations.append(f"line {line_no}: comma-separated list longer than 100")
    return violations


def token_scan_text(text: str):
    credential_hits = []
    for name, pattern in TOKEN_PATTERNS.items():
        for m in pattern.finditer(text):
            credential_hits.append(f"{name}@{m.start()}")
    hex64 = sorted(set(HEX64_RE.findall(text)))
    return credential_hits, hex64


def split_sections(text: str):
    matches = list(re.finditer(r"(?m)^##\s+(\d+)\.\s*(.*)$", text))
    sections = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[m.group(1)] = {"title": m.group(2).strip(), "text": text[m.start():end]}
    return sections


def extract_behaviour_blocks(sec2_text: str):
    matches = list(re.finditer(r"(?m)^###\s+2\.(\d+)\b(.*)$", sec2_text))
    blocks = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(sec2_text)
        blocks[int(m.group(1))] = {
            "title": m.group(2).strip(),
            "text": sec2_text[m.start():end],
        }
    return blocks


def token_numbers(line: str):
    return [m.group(0) for m in NUM_RE.finditer(line)]


def number_matches(tok: str, result_numbers) -> bool:
    clean = tok.replace(",", "")
    try:
        q = float(clean)
    except ValueError:
        return False
    if "." not in tok and "e" not in tok.lower():
        return any(abs(v - q) < 1e-9 for v in result_numbers)
    decimals = len(tok.split(".", 1)[1]) if "." in tok else 0
    tol = 0.5 * (10.0 ** (-decimals)) + 1e-12
    return any(abs(v - q) <= tol for v in result_numbers)


DERIVED_RE = re.compile(
    r"^\s*-\s*Derived:\s*([+-]?[\d,]+(?:\.\d+)?)\s*=\s*([+-]?[\d,]+(?:\.\d+)?)\s*-\s*"
    r"([+-]?[\d,]+(?:\.\d+)?)\s*\(\s*derivation rule:\s*([^()]+)\)\s*$"
)


def check_summary_numbers(sec2_text: str, result_numbers):
    checked = 0
    unmatched = []
    derived_checked = 0
    derived_bad = []
    for line in sec2_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("- Result:"):
            continue
        dm = DERIVED_RE.match(line)
        if dm:
            val_s, a_s, b_s, rule = dm.groups()
            val = float(val_s.replace(",", ""))
            a = float(a_s.replace(",", ""))
            b = float(b_s.replace(",", ""))
            derived_checked += 1
            if not rule.strip():
                derived_bad.append(f"empty derivation rule: {line.strip()}")
            if not (number_matches(a_s, result_numbers) and number_matches(b_s, result_numbers)):
                derived_bad.append(f"operand not in results: {line.strip()}")
            if abs(val - (a - b)) > 1e-9:
                derived_bad.append(f"derived value mismatch: {line.strip()}")
            continue
        for tok in token_numbers(line):
            checked += 1
            if not number_matches(tok, result_numbers):
                unmatched.append(tok)
    return {
        "numbers_checked": checked,
        "unmatched": unmatched,
        "derived_checked": derived_checked,
        "derived_bad": derived_bad,
    }


def expected_hex64_digests(results):
    allowed = set()
    for obj in results.values():
        for s in iter_strings(obj):
            allowed.update(HEX64_RE.findall(s))
    return allowed


def run_checks(root: Path, report_path: Path | None = None, extra_files=None):
    root = Path(root)
    if report_path is None:
        report_path = root / REPORT_REL
    checks = {}
    failed = []
    result_files = {}
    results = {}
    result_hashes = {}
    numbers = []

    report_exists = report_path.exists()
    checks["report_exists"] = report_exists
    report_text = report_path.read_text(encoding="utf-8") if report_exists else ""

    for tname, rel in RESULT_RELPATHS.items():
        p = root / rel
        exists = p.exists()
        sha = sha256_file(p) if exists else None
        result_files[tname] = {"path": rel, "exists": exists, "sha256": sha}
        if exists:
            obj = load_json(p)
            results[tname] = obj
            result_hashes[tname] = sha
            numbers.extend(iter_numbers(obj))

    t7c_path = root / T7_COMPARISON_REL
    t7comp = load_json(t7c_path) if t7c_path.is_file() else None
    if t7comp is not None:
        results["t7comp"] = t7comp
        numbers.extend(iter_numbers(t7comp))

    checks["all_result_files_exist"] = all(v["exists"] for v in result_files.values()) and len(result_files) == 8

    # Basic header
    checks["title_present"] = report_text.lstrip().startswith("# ")
    checks["banner_present"] = BANNER in report_text
    checks["stamp_present"] = STAMP in report_text
    checks["date_present"] = re.search(r"(?i)\bDate:\s*\d{4}-\d{2}-\d{2}", report_text) is not None
    checks["goal_path_cited"] = "runs/tasks/p0-impl-audit.md" in report_text

    sections = split_sections(report_text)
    checks["seven_sections_present"] = all(str(i) in sections for i in range(1, 8))

    checks["result_sha256_recorded"] = all(
        (result_hashes.get(t) is not None and result_hashes[t] in report_text) for t in RESULT_RELPATHS
    )

    # Section 2: verdict / headline summary
    sec2 = sections.get("2", {}).get("text", "")
    checks["verdict_section_titled"] = "verdict" in sections.get("2", {}).get("title", "").lower()
    blocks = extract_behaviour_blocks(sec2)
    behaviour_ok = len(blocks) == 8
    paths_ok = len(blocks) == 8
    obs_ok = len(blocks) == 8
    for num, label in BEHAVIOURS:
        b = blocks.get(num)
        if not b:
            behaviour_ok = False
            paths_ok = False
            obs_ok = False
            continue
        if label.lower() not in b["title"].lower():
            behaviour_ok = False
        if RESULT_RELPATHS[f"t{num}"] not in b["text"]:
            paths_ok = False
        if "- Observed:" not in b["text"] or "- Result:" not in b["text"]:
            obs_ok = False
    checks["eight_behaviours_present"] = behaviour_ok
    checks["eight_result_paths_cited"] = paths_ok
    checks["each_behaviour_has_observed_and_result"] = obs_ok

    summary = check_summary_numbers(sec2, numbers)
    checks["summary_numbers_trace"] = len(summary["unmatched"]) == 0 and summary["numbers_checked"] > 0
    checks["derived_differences_valid"] = len(summary["derived_bad"]) == 0

    # Section 3: discrepancies
    sec3 = sections.get("3", {}).get("text", "")
    checks["discrepancies_section_complete"] = all(
        re.search(marker, sec3) for marker in DISCREPANCY_MARKERS
    )
    t8 = results.get("t8", {})
    quote = t8.get("verbatim_quote", "")
    overrun = t8.get("compute_overrun_quote", "")
    checks["t8_quotes_exact"] = bool(quote) and quote in report_text and bool(overrun) and overrun in report_text

    # Section 4: data manifest
    sec4 = sections.get("4", {}).get("text", "")
    manifest_ok = all(lit in sec4 for lit in MANIFEST_LITERALS)
    metadata_sha = results.get("t2", {}).get("metadata_sha256", "")
    checkpoint_sha = results.get("t6", {}).get("checkpoint_sha256", "")
    archive_sha = results.get("t1", {}).get("official_api_sha256", "")
    manifest_hashes = [metadata_sha, checkpoint_sha, archive_sha]
    manifest_hashes_ok = all(bool(h) and h in sec4 for h in manifest_hashes)
    checks["data_manifest_fields_present"] = manifest_ok and manifest_hashes_ok
    checks["manifest_hashes_match_results"] = manifest_hashes_ok

    # Section 5: checks and hygiene
    sec5 = sections.get("5", {}).get("text", "")
    test_counts_ok = True
    for tname, expected in EXPECTED_TEST_COUNTS.items():
        m = re.search(rf"(?im)^.*\b{tname}\b[^\n]*?(\d+)\s+(?:tests?\s+)?passed", sec5)
        if not m or int(m.group(1)) != expected:
            test_counts_ok = False
    checks["hygiene_test_counts"] = test_counts_ok
    checks["hygiene_token_scan_zero"] = "0 credential hits" in sec5
    checks["hygiene_colab_empty"] = bool(re.search(r"(?i)colab sessions", sec5)) and bool(
        re.search(r"(?i)no active sessions|empty", sec5)
    )
    checks["hygiene_folder_under_200mb"] = bool(re.search(r"(?i)(<\s*200\s*MB|under\s*200\s*MB)", sec5)) and "runs/paper0/audit" in sec5
    checks["hygiene_banner_wrapper"] = BANNER in sec5 and STAMP in sec5

    # Section 6: compute booked
    sec6 = sections.get("6", {}).get("text", "")
    rows_ok = True
    for n in range(1, 8):
        found = False
        for line in sec6.splitlines():
            if re.match(rf"^\|\s*t{n}\b", line) and len(UTC_RE.findall(line)) >= 2 and "CPU-h" in line and (
                "COMPLETE" in line or "ERROR" in line
            ):
                found = True
        if not found:
            rows_ok = False
    checks["compute_rows_t1_t7"] = rows_ok
    mac_ok = True
    for tname in ("t8", "t9"):
        if not any(re.match(rf"^\|\s*{tname}\b", line) and "0" in line for line in sec6.splitlines()):
            mac_ok = False
    checks["compute_mac_only_rows"] = mac_ok
    checks["compute_untouched_statement"] = all(
        s in sec6 for s in ("runs/sessions.jsonl", "STATUS.md", "decisions", "paper0/", "untouched")
    )

    # Section 7: acceptance matrix
    sec7 = sections.get("7", {}).get("text", "")
    blocks7 = {}
    m7 = list(re.finditer(r"(?m)^###\s+(t[1-8])\b(.*)$", sec7))
    for i, m in enumerate(m7):
        end = m7[i + 1].start() if i + 1 < len(m7) else len(sec7)
        blocks7[m.group(1)] = sec7[m.start():end]
    acc_ok = all(f"t{i}" in blocks7 for i in range(1, 9))
    for tname, block in blocks7.items():
        if "PASS" not in block or "per-unit" not in block:
            acc_ok = False
    checks["acceptance_matrix_complete"] = acc_ok
    t1_block = blocks7.get("t1", "")
    t5_block = blocks7.get("t5", "")
    checks["acceptance_t1_not_run_noted"] = "NOT RUN" in t1_block
    checks["acceptance_t5_fail_noted"] = "FAIL" in t5_block

    # Claims consistency: literal statements in report and JSON values match
    claims_ok = True
    for tname, keypath, expected, literal in CLAIMS:
        val = get_path(results.get(tname, {}), keypath)
        if val != expected:
            claims_ok = False
        if literal not in report_text:
            claims_ok = False
    checks["claims_consistent"] = claims_ok

    # Banners/stamps in result JSONs
    banner_ok = True
    for tname in [f"t{i}" for i in range(1, 9)]:
        obj = results.get(tname, {})
        if obj.get("banner") != BANNER:
            banner_ok = False
        stamp_val = str(obj.get("stamp", ""))
        if tname != "t8" and not stamp_val.startswith(STAMP):
            banner_ok = False
    checks["results_banner_stamp"] = banner_ok

    # Banned per-unit ids in results
    banned_violations = []
    for tname, obj in results.items():
        banned_violations.extend(json_banned_violations(obj, tname))
    checks["no_banned_ids_in_results"] = len(banned_violations) == 0

    report_banned = report_banned_violations(report_text)
    checks["no_banned_ids_in_report"] = len(report_banned) == 0

    # Token-shaped scan
    if extra_files is None:
        extra_files = [
            Path(__file__).resolve(),
            Path(__file__).resolve().with_name("test_t9_check_report.py"),
            root / REPORT_REL,
            root / "runs/paper0/audit/t9/NOTES.md",
            root / "runs/paper0/audit/t9/check.json",
        ]
    allowed_hex64 = expected_hex64_digests(results)
    if t7c_path.is_file():
        allowed_hex64.add(sha256_file(t7c_path))
    report_hex64 = sorted(set(HEX64_RE.findall(report_text)))
    actual_token_hits = []
    for f in extra_files:
        p = Path(f)
        if not p.is_file() or p.resolve() == report_path.resolve():
            continue
        hits, _ = token_scan_text(p.read_text(encoding="utf-8", errors="replace"))
        actual_token_hits.extend(f"{p.name}:{h}" for h in hits)
    report_hits, _ = token_scan_text(report_text)
    actual_token_hits.extend(f"report:{h}" for h in report_hits)
    checks["token_scan_zero_credential_hits"] = len(actual_token_hits) == 0
    unknown_report_hex = [h for h in report_hex64 if h not in allowed_hex64 and h not in set(result_hashes.values())]
    checks["report_hex64_all_known_digests"] = len(unknown_report_hex) == 0

    for name, ok in checks.items():
        if not ok:
            failed.append(name)

    out = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK,
        "utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "report": str(report_path),
        "report_sha256": sha256_file(report_path) if report_exists else None,
        "result_files": result_files,
        "summary_numbers_checked": summary["numbers_checked"],
        "derived_differences_checked": summary["derived_checked"],
        "summary_numbers_unmatched": summary["unmatched"],
        "derived_differences_bad": summary["derived_bad"],
        "banned_id_violations": banned_violations + report_banned,
        "token_hits": actual_token_hits,
        "unknown_report_hex64": unknown_report_hex,
        "checks": checks,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed_checks": failed,
        "all_checks_true": len(failed) == 0,
    }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="p0-audit-t9 report checker (read-only)")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--report", default=None)
    parser.add_argument("--out", default="runs/paper0/audit/t9/check.json")
    parser.add_argument("--token-scan", action="store_true", help="print token-shape scan JSON to stdout")
    parser.add_argument("--scan-paths", nargs="*", default=None)
    args = parser.parse_args(argv)

    root = Path(args.root)
    report = Path(args.report) if args.report else root / REPORT_REL

    if args.token_scan:
        paths = [Path(p) for p in (args.scan_paths or [])]
        hits = []
        hex64_all = []
        files = []
        for p in paths:
            if p.is_file():
                files.append(str(p))
                h, hx = token_scan_text(p.read_text(encoding="utf-8", errors="replace"))
                hits.extend(f"{p.name}:{x}" for x in h)
                hex64_all.extend(hx)
            elif p.is_dir():
                for q in sorted(p.rglob("*")):
                    if q.is_file() and "out" not in q.parts:
                        files.append(str(q))
                        h, hx = token_scan_text(q.read_text(encoding="utf-8", errors="replace"))
                        hits.extend(f"{q.name}:{x}" for x in h)
                        hex64_all.extend(hx)
        print(json.dumps({
            "banner": BANNER,
            "stamp": STAMP,
            "task": TASK,
            "files_scanned": len(files),
            "files": files,
            "credential_hits": len(hits),
            "hits": hits,
            "hex64_digest_values_seen": len(set(hex64_all)),
            "token_files_opened": False,
        }, indent=2, sort_keys=True))
        return 0

    res = run_checks(root, report)
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_checks_true": res["all_checks_true"],
        "n_checks": res["n_checks"],
        "n_failed": res["n_failed"],
        "failed_checks": res["failed_checks"],
        "summary_numbers_checked": res["summary_numbers_checked"],
        "derived_differences_checked": res["derived_differences_checked"],
        "out": str(out_path),
    }, indent=2, sort_keys=True))
    return 0 if res["all_checks_true"] else 1


if __name__ == "__main__":
    sys.exit(main())
