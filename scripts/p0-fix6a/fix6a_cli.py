#!/usr/bin/env python3
"""fix6a_cli.py -- Paper 0 p0-fix6a Mac CLI (dry-run, emit, finalize, verify, token scan).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-10)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

The Mac never reads dataset rows, labels, metadata or features. This CLI
reads aggregate fix5a results (expected pin values), local label-free fix1
score file hashes, immutable input pins from fix5a, and the pulled outputs.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import ast
import base64
import json
import py_compile
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_FIX5A = _HERE.parent / "p0-fix5a"
_ROB = _HERE.parent / "rob"
for _p in (str(_HERE), str(_ROB), str(_FIX5A)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import fix5a_analysis as A5  # noqa: E402
import fix5a_cli as C5  # noqa: E402
import fix6a_analysis as A  # noqa: E402

USER = C5.USER
TASK_ID = A.TASK_ID
HEADER = A.POST_PROTOCOL_HEADER
BANNER = A.BANNER
STAMP = A.STAMP
DEFAULT_WALL_CAP_S = 7200.0
PAYLOAD_FILES = ("rob_engine.py", "fix5a_analysis.py", "fix6a_analysis.py",
                 "fix6a_kernel.py")

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Paper 0 p0-fix6a size-matched training control kernel (private Kaggle CPU script).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-10)
Tier X: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload (b64+zlib) of the fix1 engine, the fix5a
analysis module and the p0-fix6a analysis/kernel modules; verifies mounted
input pins; fits Arm C (all-image scoring) and Arm S (size-matched negative
draws, 20 draws per partition, cut to 10 if timed > 2 h) and writes aggregate
results, tables, a full-precision verification record, manifest and one
compact per-draw label-free score file.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import tempfile
import zlib

BANNER = __BANNER__
STAMP = __STAMP__
EMBED = json.loads(__EMBED__)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="fix6a_payload_")
    for rel, meta in EMBED["payload"].items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise RuntimeError("payload_sha256_mismatch: " + rel)
        path = os.path.join(root, rel)
        with open(path, "wb") as fh:
            fh.write(blob)
    return root


def main():
    root = None
    try:
        root = _boot_payload()
        sys.path.insert(0, root)
        import fix6a_kernel as K
        return int(K.kernel_main(EMBED))
    except Exception as exc:  # noqa: BLE001
        msg = "%s: %s" % (type(exc).__name__, str(exc))
        print(msg[:600], flush=True)
        try:
            with open("/kaggle/working/fix6a_boot_error.json", "w",
                      encoding="utf-8") as fh:
                json.dump({"header": __HEADER__,
                           "task": "p0-fix6a", "error": msg[:600]}, fh)
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
'''


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical_json(obj):
    return json.dumps(A.py(obj), sort_keys=True)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(A.py(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return C5.sha256_file(path)


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return C5.sha256_file(path)


def _b64_zlib(blob):
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def find_repo_root(start=None):
    p = Path(start or _HERE).resolve()
    for cand in [p] + list(p.parents):
        if (cand / "paper0" / "PROTOCOL.md").is_file() and \
                (cand / "paper0" / "DEVIATIONS.md").is_file():
            return cand
    raise RuntimeError("repo_root_not_found")


# --------------------------------------------------------------------------- #
# Expected pins (aggregate values only)
# --------------------------------------------------------------------------- #
def build_expected(root):
    root = Path(root)
    feature_pins = {}
    for bb in A.REFERENCE_BACKBONES:
        pin = dict(C5.FEATURE_PINS[bb])
        man_rel = C5.FIX1_ROB_MANIFESTS[bb]
        mp = root / man_rel
        if mp.is_file():
            man = json.loads(mp.read_text(encoding="utf-8"))
            ff = man.get("feature_file") or {}
            if ff.get("bytes") is not None and int(ff["bytes"]) != int(pin["bytes"]):
                raise RuntimeError("feature pin bytes mismatch: %s" % bb)
            if ff.get("sha256") and str(ff["sha256"]).lower() != pin["sha256"]:
                raise RuntimeError("feature pin sha mismatch: %s" % bb)
            if ff.get("name") and str(ff["name"]) != pin["file"]:
                raise RuntimeError("feature pin file mismatch: %s" % bb)
        feature_pins[bb] = pin
    score_files = {}
    for bb in A.REFERENCE_BACKBONES:
        d = C5.FIX1_DIRS[bb]
        for salt in A.P0_SALTS:
            for pooling in A.POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                p = root / "runs" / "paper0" / d / "scores" / (cid + ".csv.gz")
                if not p.is_file():
                    raise RuntimeError("missing fix1 score file: %s" % p)
                score_files[cid] = {
                    "dataset": C5.SCORES_DATASET,
                    "remote_name": cid + ".bin",
                    "bytes": int(p.stat().st_size),
                    "sha256": C5.sha256_file(p),
                    "source_file": "runs/paper0/%s/scores/%s.csv.gz" % (d, cid),
                }
    f5_rel = "runs/paper0/p0-fix5a/out/fix5a_results.json"
    f5_path = root / f5_rel
    f5 = json.loads(f5_path.read_text(encoding="utf-8"))
    f5_sha = C5.sha256_file(f5_path)
    expected_fix5a = {}
    for cell in A.CELLS:
        e = f5["item1_c_on_all"][cell]["estimands"]
        expected_fix5a[cell] = {}
        for name in ("delta_select_A", "delta_select_C_all_restricted"):
            expected_fix5a[cell][name] = {
                "point": float(e[name]["point"]),
                "ci": [float(x) for x in e[name]["ci"]],
                "n_used": int(e[name]["n_used"]),
                "n_dropped": int(e[name]["n_dropped"]),
            }
    return {
        "feature_pins": feature_pins,
        "metadata_pins": dict(C5.METADATA_PINS),
        "score_files": score_files,
        "expected_fix5a": expected_fix5a,
        "fix5a_source": {"file": f5_rel, "sha256": f5_sha},
    }


# --------------------------------------------------------------------------- #
# Kernel emit
# --------------------------------------------------------------------------- #
def dataset_sources(extra_datasets=None):
    return list(C5.ALL_DATASET_SOURCES) + [str(x) for x in (extra_datasets or [])]


def kernel_metadata(slug, wall_cap_s=DEFAULT_WALL_CAP_S,
                    extra_datasets=None):
    meta = C5.kernel_metadata(slug, wall_cap_s=wall_cap_s)
    meta["dataset_sources"] = dataset_sources(extra_datasets)
    return meta


def validate_kernel_metadata(meta, extra_datasets=None):
    problems = []
    if meta.get("is_private") is not True:
        problems.append("not_private")
    if meta.get("enable_gpu") is not False:
        problems.append("gpu_enabled")
    if meta.get("enable_tpu") is not False:
        problems.append("tpu_enabled")
    if meta.get("enable_internet") is not False:
        problems.append("internet_enabled")
    if meta.get("kernel_type") != "script":
        problems.append("not_script")
    if meta.get("language") != "python":
        problems.append("not_python")
    if meta.get("dataset_sources") != dataset_sources(extra_datasets):
        problems.append("dataset_sources_mismatch")
    if meta.get("kernel_sources") != []:
        problems.append("kernel_sources_not_empty")
    if meta.get("competition_sources") != []:
        problems.append("competition_sources_not_empty")
    if meta.get("code_file") != "main.py":
        problems.append("code_file_mismatch")
    if not (1 <= int(meta.get("session_timeout_seconds", 0)) <= 43200):
        problems.append("session_timeout_invalid")
    if problems:
        raise RuntimeError("kernel_metadata_invalid: %s" % problems)
    return True


def emit_kernel(kernel_dir, *, slug, expected, freeze_gate,
                wall_cap_s=DEFAULT_WALL_CAP_S, synthetic=False,
                n_draws_planned=None, n_boot=None, seed=None, alpha=None,
                module_dir=None, extra_datasets=None):
    kdir = Path(kernel_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    module_dir = Path(module_dir or _HERE).resolve()
    payload = {}
    for rel in PAYLOAD_FILES:
        if rel == "rob_engine.py":
            src = module_dir.parent / "rob" / rel
        elif rel == "fix5a_analysis.py":
            src = module_dir.parent / "p0-fix5a" / rel
        else:
            src = module_dir / rel
        blob = src.read_bytes()
        payload[rel] = {"sha256": A.sha256_bytes(blob),
                        "bytes": int(len(blob)), "b64": _b64_zlib(blob)}
    embed = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID,
        "synthetic": bool(synthetic),
        "enforce_pins": not bool(synthetic),
        "protocol_sha256": freeze_gate.get("protocol_sha256"),
        "freeze_sha256": freeze_gate.get("freeze_sha256"),
        "freeze_gate": freeze_gate,
        "metadata_pins": dict(expected["metadata_pins"]),
        "feature_pins": expected["feature_pins"],
        "expected": {
            "score_files": expected["score_files"],
            **expected["expected_fix5a"],
        },
        "fix5a_source": expected["fix5a_source"],
        "n_draws_planned": int(A.N_DRAWS_PLANNED if n_draws_planned is None
                               else n_draws_planned),
        "n_boot": int(A.BOOT_N if n_boot is None else n_boot),
        "seed": int(A.BOOT_SEED if seed is None else seed),
        "alpha": float(A.ALPHA if alpha is None else alpha),
        "wall_cap_s": float(wall_cap_s),
        "kernel_slug": str(slug),
        "input_datasets": dataset_sources(extra_datasets),
        "payload": payload,
    }
    text = (KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__HEADER__", repr(HEADER))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    main_path = kdir / "main.py"
    write_text_atomic(main_path, text)
    meta = kernel_metadata(slug, wall_cap_s=wall_cap_s,
                           extra_datasets=extra_datasets)
    validate_kernel_metadata(meta, extra_datasets=extra_datasets)
    meta_path = kdir / "kernel-metadata.json"
    write_json_atomic(meta_path, meta)
    return {
        "task": TASK_ID, "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "created_utc": utc_now(), "ok": True,
        "kernel_slug": str(slug), "kernel_slug_ref": USER + "/" + str(slug),
        "main_sha256": C5.sha256_file(main_path),
        "metadata_sha256": C5.sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in payload.items()},
        "embed_pins": {
            "protocol_sha256": embed["protocol_sha256"],
            "freeze_sha256": embed["freeze_sha256"],
            "synthetic": embed["synthetic"],
            "enforce_pins": embed["enforce_pins"],
            "n_draws_planned": embed["n_draws_planned"],
            "n_boot": embed["n_boot"], "seed": embed["seed"],
            "alpha": embed["alpha"], "wall_cap_s": embed["wall_cap_s"],
            "n_fix1_score_files": len(expected["score_files"]),
            "fix5a_source": expected["fix5a_source"],
        },
        "metadata": meta,
    }


def parse_embed_from_main(main_path):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        raise RuntimeError("embed_not_found")
    return json.loads(ast.literal_eval(m.group(1)))


def payload_roundtrip(kernel_dir, module_dir=None):
    kdir = Path(kernel_dir)
    embed = parse_embed_from_main(kdir / "main.py")
    module_dir = Path(module_dir or _HERE).resolve()
    details = {}
    ok = True
    for rel, meta in embed.get("payload", {}).items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = A.sha256_bytes(blob)
        if rel == "rob_engine.py":
            src = module_dir.parent / "rob" / rel
        elif rel == "fix5a_analysis.py":
            src = module_dir.parent / "p0-fix5a" / rel
        else:
            src = module_dir / rel
        want = C5.sha256_file(src)
        good = bool(got == meta["sha256"] == want)
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got,
                        "module_sha256": want}
    return {"ok": bool(ok and details), "files": details}


def dry_run(root, out_root, slug, wall_cap_s=DEFAULT_WALL_CAP_S,
            module_dir=None, extra_datasets=None):
    root = Path(root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    gate = C5.build_freeze_gate(root)
    if not gate["ok"] or not gate["all_recorded_match"]:
        raise RuntimeError("freeze_gate_failed")
    expected = build_expected(root)
    rec = emit_kernel(kdir, slug=slug, expected=expected, freeze_gate=gate,
                      wall_cap_s=wall_cap_s, module_dir=module_dir,
                      extra_datasets=extra_datasets)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text(
        encoding="utf-8"))
    validate_kernel_metadata(meta, extra_datasets=extra_datasets)
    rt = payload_roundtrip(kdir, module_dir=module_dir)
    scan = C5.token_scan([kdir, Path(__file__).resolve(),
                          _HERE / "fix6a_analysis.py",
                          _HERE / "fix6a_kernel.py"])
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "dataset_sources": meta.get("dataset_sources"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "payload_roundtrip": bool(rt["ok"]),
        "credential_hits": int(scan["credential_hits"]),
        "n_fix1_score_files": len(expected["score_files"]),
        "fix5a_source": expected["fix5a_source"],
        "freeze_verified": True,
        "protocol_sha256": gate["protocol_sha256"],
        "freeze_sha256": gate["freeze_sha256"],
    }
    checks["ok"] = bool(checks["compiles"] and checks["is_private"]
                        and checks["enable_gpu"] is False
                        and checks["enable_tpu"] is False
                        and checks["enable_internet"] is False
                        and checks["payload_roundtrip"]
                        and checks["credential_hits"] == 0)
    rec["checks"] = checks
    rec["payload_roundtrip"] = rt
    rec["token_scan"] = scan
    write_json_atomic(out_root / "build_record.json", rec)
    return rec


# --------------------------------------------------------------------------- #
# Finalize + verify
# --------------------------------------------------------------------------- #
PULLED_FILES = ("fix6a_results.json", "fix6a_verify.json",
                "fix6a_manifest.json", "fix6a_events.jsonl",
                "fix6a_tables.md", "fix6a_scores.npz")


def _find_pulled(pulled):
    found = {}
    for p in Path(pulled).rglob("*"):
        if p.is_file():
            found.setdefault(p.name, []).append(p)
    return found


def verify_result_doc(results, verify_doc=None):
    problems = []
    if results.get("header") != HEADER:
        problems.append("results_header_mismatch")
    if results.get("task") != TASK_ID:
        problems.append("results_task_mismatch")
    if results.get("banner") != BANNER or results.get("stamp") != STAMP:
        problems.append("results_banner_or_stamp_mismatch")
    if "pre-specified" in json.dumps(results).lower():
        problems.append("results_contains_pre_specified")
    agg = E.assert_aggregate_only(results)
    if agg:
        problems.append("results_not_aggregate_only")
    checks = results.get("checks") or {}
    for k in ("arm_s_mask_checks_all_pass", "s_counts_equal_armc_all_pass",
              "no_test_patient_all_pass"):
        if checks.get(k) is not True:
            problems.append("check_failed:" + k)
    if results.get("synthetic") is not True:
        if checks.get("fix5a_equality_all_pass") is not True:
            problems.append("check_failed:fix5a_equality_all_pass")
    nd = int((results.get("draws") or {}).get("n_draws", -1))
    if nd not in (A.N_DRAWS_REDUCED, A.N_DRAWS_PLANNED):
        problems.append("n_draws_invalid")
    if verify_doc is not None:
        if verify_doc.get("full_precision_all_equal") is not True:
            problems.append("verify_full_precision_not_equal")
        if int(verify_doc.get("n_mismatches", -1)) != 0:
            problems.append("verify_has_mismatches")
        if verify_doc.get("all_mandatory_checks_pass") is not True:
            problems.append("verify_mandatory_not_pass")
        if verify_doc.get("header") != HEADER or \
                verify_doc.get("task") != TASK_ID:
            problems.append("verify_header_mismatch")
    return {"ok": bool(not problems), "problems": problems}


def finalize(root, pulled, out_dir, *, kernel_slug=None, kernel_version=None):
    root = Path(root)
    pulled = Path(pulled)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    found = _find_pulled(pulled)
    local = {}
    for name in PULLED_FILES:
        hits = found.get(name) or []
        if len(hits) == 0:
            problems.append("missing_" + name)
            continue
        if len(hits) > 1:
            problems.append("duplicate_" + name)
        local[name] = hits[0]
    if problems:
        raise RuntimeError("finalize_missing_files: %s" % problems[:8])
    manifest = json.loads(local["fix6a_manifest.json"].read_text(
        encoding="utf-8"))
    results = json.loads(local["fix6a_results.json"].read_text(
        encoding="utf-8"))
    verify_doc = json.loads(local["fix6a_verify.json"].read_text(
        encoding="utf-8"))
    for label, doc in (("manifest", manifest), ("results", results),
                       ("verify", verify_doc)):
        if doc.get("header") != HEADER:
            problems.append(label + "_header_mismatch")
        if doc.get("task") != TASK_ID:
            problems.append(label + "_task_mismatch")
        agg = E.assert_aggregate_only(doc)
        if agg:
            problems.append("%s_not_aggregate_only:%d" % (label, len(agg)))
    # manifest file hashes
    listed = manifest.get("files") or {}
    notes = {}
    for name, meta in sorted(listed.items()):
        if name not in local:
            problems.append("manifest_file_missing:" + name)
            continue
        p = local[name]
        bytes_ok = int(p.stat().st_size) == int(meta.get("bytes", -1))
        sha_ok = C5.sha256_file(p) == str(meta.get("sha256", "")).lower()
        if not (bytes_ok and sha_ok) and name == "fix6a_events.jsonl":
            # The kernel wrote the manifest before emitting its final
            # kernel_done event; verify the manifest pinned the file without
            # that one trailing line.
            raw = p.read_bytes()
            lines = raw.splitlines(keepends=True)
            body = b"".join(lines[:-1]) if len(lines) > 1 else b""
            try:
                last = json.loads(lines[-1].decode("utf-8"))
            except Exception:  # noqa: BLE001
                last = {}
            if (last.get("event") == "kernel_done"
                    and len(body) == int(meta.get("bytes", -1))
                    and A.sha256_bytes(body)
                    == str(meta.get("sha256", "")).lower()):
                notes["fix6a_events_tail"] = (
                    "manifest pinned fix6a_events.jsonl before the kernel "
                    "appended its final kernel_done line; file minus that "
                    "line matches the manifest bytes and sha256 exactly")
                bytes_ok = sha_ok = True
        if not bytes_ok:
            problems.append("manifest_bytes_mismatch:" + name)
        if not sha_ok:
            problems.append("manifest_sha_mismatch:" + name)
    for name in PULLED_FILES:
        if name == "fix6a_manifest.json":
            continue
        if name not in listed:
            problems.append("manifest_missing_entry:" + name)
    for field, name in (("results_sha256", "fix6a_results.json"),
                        ("verify_sha256", "fix6a_verify.json"),
                        ("tables_sha256", "fix6a_tables.md"),
                        ("scores_sha256", "fix6a_scores.npz")):
        if manifest.get(field) != C5.sha256_file(local[name]):
            problems.append("manifest_%s_mismatch" % field)
    # result checks
    v = verify_result_doc(results, verify_doc)
    problems.extend(v["problems"])
    # tables md equals render from results
    tables_expected = A.render_tables_md(
        results, "out/fix6a_results.json",
        manifest.get("results_sha256"))
    if local["fix6a_tables.md"].read_text(encoding="utf-8") != tables_expected:
        problems.append("tables_md_not_equal_render_of_results")
    # scores npz schema / no labels
    with np.load(str(local["fix6a_scores.npz"]), allow_pickle=False) as z:
        files_npz = sorted(z.files)
        n_draws = int(np.asarray(z["n_draws"]).ravel()[0])
        if n_draws != int(results["draws"]["n_draws"]):
            problems.append("scores_npz_n_draws_mismatch")
        shape_S = tuple(int(x) for x in z["scores_S"].shape)
        shape_A = tuple(int(x) for x in z["scores_A"].shape)
        shape_C = tuple(int(x) for x in z["scores_C"].shape)
        pids = [str(x) for x in z["patient_ids"].tolist()]
        cells = [str(x) for x in z["cells"].tolist()]
        parts = [str(x) for x in z["partitions"].tolist()]
        if shape_S != (len(A.CELLS), len(A.P0_SALTS), n_draws, E.N_PATIENTS):
            problems.append("scores_npz_shape_S")
        if shape_A != (len(A.CELLS), len(A.P0_SALTS), E.N_PATIENTS) or \
                shape_C != shape_A:
            problems.append("scores_npz_shape_AC")
        if pids != sorted(pids) or len(pids) != E.N_PATIENTS:
            problems.append("scores_npz_patient_ids")
        if cells != list(A.CELLS) or parts != list(A.P0_SALTS):
            problems.append("scores_npz_cells_or_partitions")
        for forbidden in ("label", "labels", "biopsied", "diagnostic",
                          "diagnosis", "y"):
            if forbidden in files_npz:
                problems.append("scores_npz_has_forbidden_key:" + forbidden)
        for key in ("scores_S", "scores_A", "scores_C"):
            if not np.all(np.isfinite(np.asarray(z[key], dtype=np.float64))):
                problems.append("scores_npz_non_finite:" + key)
    # copy out
    total = 0
    copied = {}
    for name in PULLED_FILES:
        dst = out_dir / name
        dst.write_bytes(local[name].read_bytes())
        total += int(dst.stat().st_size)
        copied[name] = {"bytes": int(dst.stat().st_size),
                        "sha256": C5.sha256_file(dst)}
    if total > 50 * 1024 * 1024:
        problems.append("out_dir_over_50MB")
    rec = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID, "created_utc": utc_now(),
        "ok": bool(not problems), "problems": problems, "notes": notes,
        "kernel_slug": kernel_slug, "kernel_version": kernel_version,
        "n_files_verified": int(len(copied)),
        "total_bytes_out": int(total),
        "files": copied,
        "n_draws": int(results["draws"]["n_draws"]),
        "reduced": bool(results["draws"]["reduced"]),
        "checks": {
            "arm_s_mask_checks_all_pass":
                results["checks"]["arm_s_mask_checks_all_pass"],
            "s_counts_equal_armc_all_pass":
                results["checks"]["s_counts_equal_armc_all_pass"],
            "no_test_patient_all_pass":
                results["checks"]["no_test_patient_all_pass"],
            "fix5a_equality_all_pass":
                results["checks"].get("fix5a_equality_all_pass"),
            "verify_full_precision_all_equal":
                verify_doc["full_precision_all_equal"],
        },
    }
    write_json_atomic(out_dir / "fix6a_finalize.json", rec)
    return rec


def cli_main(argv=None):
    ap = argparse.ArgumentParser(description="p0-fix6a Mac CLI")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify-result", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--kernel-dir", default=None)
    ap.add_argument("--kernel-slug", default="p0-fix6a-cpu")
    ap.add_argument("--extra-dataset", action="append", default=[])
    ap.add_argument("--wall-cap-s", type=float, default=DEFAULT_WALL_CAP_S)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--scan-out", default=None)
    ap.add_argument("--allow-hex40", nargs="*", default=None)
    ap.add_argument("--result-file", default=None)
    args = ap.parse_args(argv)
    root = find_repo_root()
    run_root = root / "runs" / "paper0" / "p0-fix6a"
    if args.dry_run:
        rec = dry_run(root, args.out_root or run_root, args.kernel_slug,
                      wall_cap_s=args.wall_cap_s,
                      extra_datasets=args.extra_dataset)
        print(canonical_json({"ok": rec["checks"]["ok"],
                              "checks": rec["checks"]}))
        return 0 if rec["checks"]["ok"] else 1
    if args.emit:
        out_root = Path(args.out_root) if args.out_root else run_root
        out_root.mkdir(parents=True, exist_ok=True)
        kdir = Path(args.kernel_dir) if args.kernel_dir else out_root / "kernel"
        gate = C5.build_freeze_gate(root)
        expected = build_expected(root)
        rec = emit_kernel(kdir, slug=args.kernel_slug, expected=expected,
                          freeze_gate=gate, wall_cap_s=args.wall_cap_s,
                          extra_datasets=args.extra_dataset)
        write_json_atomic(out_root / "emit_record.json", rec)
        print(canonical_json({"ok": True, "kernel_slug": args.kernel_slug,
                              "main_sha256": rec["main_sha256"],
                              "metadata_sha256": rec["metadata_sha256"]}))
        return 0
    if args.finalize:
        rec = finalize(root, args.pulled or (run_root / "pulled"),
                       args.out or (run_root / "out"),
                       kernel_slug=args.kernel_slug,
                       kernel_version=args.kernel_version)
        print(canonical_json({"ok": rec["ok"],
                              "problems": rec.get("problems", [])[:10],
                              "n_files_verified": rec.get("n_files_verified")}))
        return 0 if rec["ok"] else 1
    if args.verify_result:
        p = Path(args.result_file) if args.result_file else (
            run_root / "out" / "fix6a_results.json")
        results = json.loads(p.read_text(encoding="utf-8"))
        out = verify_result_doc(results)
        print(canonical_json(out))
        return 0 if out["ok"] else 1
    if args.token_scan:
        paths = args.paths if args.paths else [
            str(_HERE), str(run_root),
            str(root / "runs" / "reports" / "p0-fix6a.md")]
        existing = [p for p in paths if Path(p).exists()]
        scan = C5.token_scan(existing, allow_hex40=args.allow_hex40)
        scan["task"] = TASK_ID
        scan["header"] = HEADER
        if args.scan_out:
            write_json_atomic(args.scan_out, scan)
        print(canonical_json(scan))
        return 0 if scan["credential_hits"] == 0 else 1
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(cli_main())
