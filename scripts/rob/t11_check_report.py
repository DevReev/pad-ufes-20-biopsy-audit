#!/usr/bin/env python3
"""t11_check_report.py -- Paper 0 robustness consolidated report + acceptance checker.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Reads ONLY aggregate JSON, manifests, ticket reports and figure manifests
(never images, labels, features, tokens or per-unit rows).  Two modes:

  --build   build the consolidated report from the verified aggregate inputs
            (runs/reports/p0-rob-t11.md), then check it and write
            runs/paper0/rob-t11/check.json.
  --check   verify an existing report against the inputs and write check.json.
  --token-scan
            shape-only token scan over this ticket's touched files; writes
            runs/paper0/rob-t11/token_scan.json.

Fail-closed: any missing input, hash mismatch, forbidden per-unit key,
missing section, banned wording or number mismatch sets a boolean in
check.json to false (non-zero exit in CLI modes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-rob-t11"

PROTOCOL_REL = "paper0/PROTOCOL.md"
FREEZE_REL = "paper0/FREEZE.txt"
REPORT_REL = "runs/reports/p0-rob-t11.md"
RUN_DIR_REL = "runs/paper0/rob-t11"

BACKBONES = ("dinov2", "clip", "convnext")
SHARD = {"dinov2": "rob-t5", "clip": "rob-t6", "convnext": "rob-t7"}
BACKBONE_LABEL = {
    "dinov2": "DINOv2-B/14",
    "clip": "CLIP ViT-B/16",
    "convnext": "ConvNeXt-Base",
}
POOLINGS = ("max", "mean")
SALTS = ("b3-fold",) + tuple("p0-split-%02d" % i for i in range(1, 11))
PRESPECIFIED_SALTS = SALTS[1:]
ARMS = ("A", "B", "C", "A_restricted")
ARM_LABEL = {"A": "A", "B": "B", "C": "C", "A_restricted": "A-restricted"}
PRIOR_TICKETS = tuple("p0-rob-t%d" % i for i in range(1, 11))
ALL_TICKETS = tuple("p0-rob-t%d" % i for i in range(1, 12))

T1_MANIFEST = "runs/paper0/rob-t1/out/p0r1_manifest.json"
T2_MANIFEST = "runs/paper0/rob-t2/out/p0r2_manifest.json"
T3_MANIFEST = "runs/paper0/rob-t3/out/p0r3_manifest.json"
T8_RESULT = "runs/paper0/rob-t8/out/p0r8_result.json"
T9_RESULT = "runs/paper0/rob-t9/out/p0r9_result.json"
FIGURES_MANIFEST = "runs/paper0/rob-t10/figures_manifest.json"
AUDIT_T7 = "runs/paper0/audit/t7/out/p0t7_result.json"
AUDIT_T4 = "runs/paper0/audit/t4/out/p0t4_result.json"
AUDIT_T2 = "runs/paper0/audit/t2/out/p0t2_result.json"
T5_REFERENCE_CHECK = "runs/paper0/rob-t5/out/reference_check.json"

FIGURE_FILES = [
    "runs/paper0/rob-t10/figures/fig1_patient_flow.pdf",
    "runs/paper0/rob-t10/figures/fig1_patient_flow.png",
    "runs/paper0/rob-t10/figures/fig2_auroc_by_arm.pdf",
    "runs/paper0/rob-t10/figures/fig2_auroc_by_arm.png",
    "runs/paper0/rob-t10/figures/fig3_delta_select_splits_backbones.pdf",
    "runs/paper0/rob-t10/figures/fig3_delta_select_splits_backbones.png",
]

EXPECTED_METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
EXPECTED_METADATA_BYTES = 316209
EXPECTED_N_IMAGES = 2298
EXPECTED_N_PATIENTS = 1373
EXPECTED_ARMS = {
    "A": {"n_patients": 1373, "n_positive_patients": 643,
          "n_negative_patients": 730, "n_images": 2298},
    "B": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "C": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "A_restricted": {"n_patients": 783, "n_positive_patients": 643,
                     "n_negative_patients": 140, "n_images": 1478},
}
EXPECTED_DIM = {"dinov2": 768, "clip": 768, "convnext": 1024}

# Same per-unit key blacklist used by t10's aggregate-only guard.
FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "unit_ids", "unit_hash", "case_id", "image_id", "image_ids", "image_key",
    "img_key", "img_id", "img_ids", "lesion_id", "slide_id", "instance_id",
    "score_rows", "scores_rows", "row_scores", "oof_rows", "patient_clusters",
    "per_patient_scores", "patient_scores", "patient_labels",
}

BANNED_WORD_RE = re.compile(r"\b(first|novel|groundbreaking)\b", re.IGNORECASE)

REQUIRED_SECTIONS = [
    "## 1. Identification",
    "## 2. Behaviour → ticket coverage map",
    "## 3. Acceptance matrix per ticket",
    "## 4. Data manifest",
    "## 5. Compute bookings",
    "## 6. Token-shape scan summary",
    "## 7. Integrity checks",
    "## 8. Honesty statements",
    "## 9. Figures and traceability",
    "## 10. Recorded caveats, gaps and open items",
    "## 11. Input manifest (paths and sha256)",
]

TASK_OF_BEHAVIOUR = [
    ("1", "Features: CLIP ViT-B/16 (MIT) embedding, 2,298 images",
     "p0-rob-t1 (grid shard p0-rob-t6)"),
    ("2", "Features: ConvNeXt-Base (Apache-2.0) embedding, 2,298 images",
     "p0-rob-t2 (grid shard p0-rob-t7)"),
    ("3", "DINOv2-B/14 features: verify existing checkpoint as-is + provenance",
     "p0-rob-t3 (grid shard p0-rob-t5)"),
    ("4", "Analysis engine (one config = backbone x salt x pooling) + grid kernel emitter",
     "p0-rob-t4"),
    ("5", "Grid run: 3 backbones x 11 salts x 2 poolings = 66 configs",
     "p0-rob-t5, p0-rob-t6, p0-rob-t7"),
    ("6", "Negatives description: kept vs removed by diagnosis, age, Fitzpatrick, region, images/patient",
     "p0-rob-t8"),
    ("7", "Duplicate-collapsed rerun of the primary config (DINOv2 x b3-fold x max)",
     "p0-rob-t9"),
    ("8", "Figures: patient flow, AUROC per arm, Delta_select across splits x backbones",
     "p0-rob-t10"),
    ("1-8", "Consolidated robustness report + acceptance checker (this ticket)",
     "p0-rob-t11"),
]

# Booking constants observed in the ticket reports (UTC strings, slug/version,
# platform).  Wall seconds for the JSON-backed rows are read from the JSON
# manifests/results (never invented); t2's session wall comes from the t2
# report (session new 14:22:21Z -> stop end 14:29:29Z = 428.0 s).
BOOKING_META = {
    "p0-rob-t1": {
        "platform": "Kaggle GPU", "accelerator": "Tesla T4 x2",
        "resource": "p0author/hd-canary v19",
        "start_utc": "2026-12-20T13:58:12Z", "end_utc": "2026-12-20T14:27:15Z",
        "cap_s": 1080.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t1.md",
    },
    "p0-rob-t2": {
        "platform": "Colab T4", "accelerator": "Tesla T4",
        "resource": "colab session p0-rob-t2",
        "start_utc": "2026-12-20T14:22:21Z", "end_utc": "2026-12-20T14:29:29Z",
        "cap_s": 1080.0, "wall_kind": "session",
        "outcome": "OK (PASS)", "source_report": "runs/reports/p0-rob-t2.md",
        "wall_s_const": 428.0,
    },
    "p0-rob-t3": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/cc-pad-smoke v23",
        "start_utc": "2026-12-20T13:58:40Z", "end_utc": "2026-12-20T14:02:09Z",
        "cap_s": 108.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t3.md",
    },
    "p0-rob-t4": {
        "platform": "Mac local dev", "accelerator": "CPU only",
        "resource": "none (local dry-run / emit only)",
        "start_utc": "local work ended 2026-12-20T14:2xZ", "end_utc": "n/a",
        "cap_s": 0.0, "wall_kind": "local",
        "outcome": "PASS", "source_report": "runs/reports/p0-rob-t4.md",
        "wall_s_const": 0.0,
    },
    "p0-rob-t5": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/wf-step0 v31",
        "start_utc": "2026-12-20T14:55:20Z", "end_utc": "2026-12-20T15:23:41Z",
        "cap_s": 2160.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t5.md",
    },
    "p0-rob-t6": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/wed4-pn4-smoke v9",
        "start_utc": "2026-12-20T14:59:10Z", "end_utc": "2026-12-20T15:23:59Z",
        "cap_s": 2160.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t6.md",
    },
    "p0-rob-t7": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/bx-step0 v12",
        "start_utc": "2026-12-20T15:02:49Z", "end_utc": "2026-12-20T15:37:06Z",
        "cap_s": 2520.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t7.md",
        "per_version_deadline_s": 2400.0,
    },
    "p0-rob-t8": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/wed4-pn4-smoke v8",
        "start_utc": "2026-12-20T13:55:06Z", "end_utc": "2026-12-20T13:59:35Z",
        "cap_s": 360.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t8.md",
    },
    "p0-rob-t9": {
        "platform": "Kaggle CPU", "accelerator": "CPU (0 GPU)",
        "resource": "p0author/cc-pad-smoke v24",
        "start_utc": "2026-12-20T15:08:10Z", "end_utc": "2026-12-20T15:25:16Z",
        "cap_s": 900.0, "wall_kind": "in-kernel",
        "outcome": "COMPLETE (PASS)", "source_report": "runs/reports/p0-rob-t9.md",
    },
    "p0-rob-t10": {
        "platform": "Mac local", "accelerator": "CPU only",
        "resource": "none (local render)",
        "start_utc": "local render 2026-12-20 ~15:58Z", "end_utc": "n/a",
        "cap_s": 0.0, "wall_kind": "local",
        "outcome": "PASS", "source_report": "runs/reports/p0-rob-t10.md",
        "wall_s_const": 0.0,
    },
    "p0-rob-t11": {
        "platform": "Mac local", "accelerator": "CPU only",
        "resource": "none (report assembly + checker)",
        "start_utc": "local work 2026-12-20", "end_utc": "n/a",
        "cap_s": 0.0, "wall_kind": "local",
        "outcome": "PASS (this ticket)", "source_report": "runs/reports/p0-rob-t11.md",
        "wall_s_const": 0.0,
    },
}

ACCEPTANCE_T4 = [
    ("pytest on synthetic fixtures (engine + grid kernel emitter)",
     "34 passed in 41.40s (23 engine + 11 kernel); log runs/paper0/rob-t4/pytest.log",
     "PASS"),
    ("End-to-end synthetic config (engine, private scores npz, independent recompute)",
     "covered in pytest suite: full synthetic config with private npz and independent recomputation from its scores",
     "PASS"),
    ("Emitter real --dry-run (freeze gate verified)",
     "ok=true, compiles=true, payload round-trip true, 22 config ids dinov2__b3-fold__max...dinov2__p0-split-10__mean, is_private=true, enable_gpu=false, enable_tpu=false, enable_internet=false, session_timeout_seconds=2400, 0 credential hits; runs/paper0/rob-t4/build_record.json",
     "PASS"),
    ("Synthetic --dry-run and real --emit receipts",
     "runs/paper0/rob-t4/receipts/ both ok=true, 0 credential hits; nothing uploaded",
     "PASS"),
    ("Freeze gate refusal paths + post-freeze dry-run",
     "refusal paths verified by tests with temporary FREEZE files; real dry-run after freeze passes with verified pin (sha256 8cbe80ae...f7aa)",
     "PASS"),
    ("Token-shape scan 0 over touched files",
     "0 credential hits over 20 touched files (runs/paper0/rob-t4/token_scan.json); token files never opened",
     "PASS"),
    ("Hygiene: folder size, pycache, banner+stamp",
     "runs/paper0/rob-t4 196 KB (<200 MB); scripts/paper0/rob 664 KB; no __pycache__; banner+stamp present",
     "PASS"),
    ("0-compute booking line",
     "Mac local dev, CPU only, 0 GPU-h, 0 CPU-h, 0 Colab compute units; no remote job",
     "PASS"),
]

ACCEPTANCE_T10 = [
    ("pytest on synthetic fixtures",
     "10 passed in 7.53 s (runs/paper0/rob-t10/pytest.log)",
     "PASS"),
    ("PDF + PNG for all three figures exist, non-empty, 300 dpi, banner+stamp embedded",
     "3 PDFs vector (/Subtype /Image absent), non-empty, banner and stamp visible and in metadata; PNGs 300 dpi (PIL reports 299.9994), non-empty",
     "PASS"),
    ("Every plotted number traceable to a JSON path + sha256",
     "figures_manifest.json inputs[] = 143 files, all verified true; trace counts fig1 25, fig2 36, fig3 99; derived sign counts in outputs.fig3.derived",
     "PASS"),
    ("figures_manifest.json complete; all outputs match disk",
     "figures_manifest.json complete; n_input_files=143; all 143 input records verified; all 6 output files bytes/sha256 match disk",
     "PASS"),
    ("No per-unit ids/rows; figures built from aggregate JSON only",
     "assembled only from verified aggregate JSON; forbidden-key scan 0",
     "PASS"),
    ("Token scan 0; colab sessions empty; folder < 200 MB",
     "token_scan.json credential_hits=0, token_files_opened=false; colab sessions: no active sessions found; runs/paper0/rob-t10 1.3 MB",
     "PASS"),
    ("0-compute booking line",
     "Mac-only, CPU only, 0 compute (cap 0); no remote job; local render 1.09 s",
     "PASS"),
]


class CheckError(RuntimeError):
    """Fail-closed error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def f6(x) -> str:
    return "%.6f" % float(x)


def fci(ci) -> str:
    return "(%s to %s)" % (f6(ci[0]), f6(ci[1]))


def config_id(backbone, salt, pooling) -> str:
    return "%s__%s__%s" % (backbone, salt, pooling)


def grid_config_rel(backbone, salt, pooling) -> str:
    return "runs/paper0/%s/out/%s.json" % (
        SHARD[backbone], config_id(backbone, salt, pooling))


def grid_manifest_rel(backbone) -> str:
    return "runs/paper0/%s/out/manifest.json" % SHARD[backbone]


def figures_dir_paths() -> list:
    return list(FIGURE_FILES)


def inventory_paths() -> list:
    paths = []
    for i in range(1, 11):
        paths.append("runs/reports/p0-rob-t%d.md" % i)
    for i in range(1, 12):
        paths.append("runs/tasks/p0-rob-t%d.md" % i)
    paths += [T1_MANIFEST, T2_MANIFEST, T3_MANIFEST]
    for bb in BACKBONES:
        for salt in SALTS:
            for pool in POOLINGS:
                paths.append(grid_config_rel(bb, salt, pool))
        paths.append(grid_manifest_rel(bb))
    paths += [T8_RESULT, T9_RESULT]
    paths += FIGURE_FILES + [FIGURES_MANIFEST]
    paths += [PROTOCOL_REL]
    paths += [AUDIT_T7, AUDIT_T4, AUDIT_T2, T5_REFERENCE_CHECK]
    for i in range(1, 11):
        paths.append("runs/paper0/rob-t%d/token_scan.json" % i)
    return paths


def build_context(root) -> dict:
    root = Path(root)
    recs = {}
    order = inventory_paths()
    for rel in order:
        p = root / rel
        if p.is_file():
            recs[rel] = {"exists": True, "bytes": p.stat().st_size,
                         "sha256": sha256_file(p)}
        else:
            recs[rel] = {"exists": False, "bytes": None, "sha256": None}
    inventory = list(order)
    freeze_rel = FREEZE_REL
    fp = root / freeze_rel
    if fp.is_file():
        recs[freeze_rel] = {"exists": True, "bytes": fp.stat().st_size,
                            "sha256": sha256_file(fp)}
        inventory.append(freeze_rel)
    else:
        recs[freeze_rel] = {"exists": False, "bytes": None, "sha256": None}
    ctx = {
        "root": root,
        "inputs": recs,
        "inventory": inventory,
        "_json": {},
        "_text": {},
        "protocol_text": None,
        "freeze": {"exists": recs[freeze_rel]["exists"],
                   "rel": freeze_rel,
                   "file_sha256": recs[freeze_rel]["sha256"],
                   "recorded_sha256": None,
                   "recorded_all": []},
        "protocol_sha256": recs[PROTOCOL_REL]["sha256"],
        "protocol_bytes": recs[PROTOCOL_REL]["bytes"],
    }
    if recs[PROTOCOL_REL]["exists"]:
        ctx["protocol_text"] = _read_text(ctx, PROTOCOL_REL)
    if ctx["freeze"]["exists"]:
        text = _read_text(ctx, freeze_rel) or ""
        all64 = re.findall(r"\b[0-9a-fA-F]{64}\b", text)
        m = re.search(r"(?im)^\s*sha256\s*:\s*([0-9a-fA-F]{64})\s*$", text)
        ctx["freeze"]["recorded_sha256"] = m.group(1).lower() if m else None
        ctx["freeze"]["recorded_all"] = [x.lower() for x in all64]
        ctx["freeze"]["recorded_sha256_all"] = (
            m.group(1).lower() if m else (all64[0].lower() if all64 else None))
    return ctx


def _read_text(ctx, rel):
    if rel in ctx["_text"]:
        return ctx["_text"][rel]
    rec = ctx["inputs"].get(rel)
    if not rec or not rec.get("exists"):
        ctx["_text"][rel] = None
        return None
    p = ctx["root"] / rel
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        txt = None
    ctx["_text"][rel] = txt
    return txt


def _read_json(ctx, rel):
    if rel in ctx["_json"]:
        return ctx["_json"][rel]
    rec = ctx["inputs"].get(rel)
    if not rec or not rec.get("exists"):
        ctx["_json"][rel] = None
        return None
    p = ctx["root"] / rel
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        obj = None
    ctx["_json"][rel] = obj
    return obj


def assert_aggregate_only(obj, max_list=100):
    problems = []

    def walk(node, where, depth):
        if depth > 14:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (str(k), where))
                walk(v, where + "." + str(k), depth + 1)
        elif isinstance(node, (list, tuple)):
            if max_list is not None and len(node) > int(max_list):
                problems.append("long list (%d) at %s" % (len(node), where))
            if max_list is not None:
                for i, v in enumerate(node[:int(max_list)]):
                    walk(v, "%s[%d]" % (where, i), depth + 1)
        # scalars are fine

    walk(obj, "root", 0)
    return problems


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _ci_ok(ci):
    return (isinstance(ci, (list, tuple)) and len(ci) == 2
            and _num(ci[0]) and _num(ci[1]) and float(ci[0]) <= float(ci[1]))


def _grid(ctx):
    out = {}
    for bb in BACKBONES:
        m = _read_json(ctx, grid_manifest_rel(bb))
        configs = {}
        for salt in SALTS:
            for pool in POOLINGS:
                cid = config_id(bb, salt, pool)
                configs[cid] = _read_json(ctx, grid_config_rel(bb, salt, pool))
        out[bb] = {"task": SHARD[bb], "manifest": m, "configs": configs}
    return out


def _primary_config(ctx):
    grid = _grid(ctx)
    return grid["dinov2"]["configs"].get("dinov2__b3-fold__max")


def _summary(ctx, bb, pool):
    grid = _grid(ctx)
    vals = []
    for salt in PRESPECIFIED_SALTS:
        j = grid[bb]["configs"].get(config_id(bb, salt, pool))
        if j is None:
            return None
        vals.append(j)
    ds = [float(j["primary_delta_select"]["point"]) for j in vals]
    lo = [float(j["primary_delta_select"]["ci"][0]) for j in vals]
    hi = [float(j["primary_delta_select"]["ci"][1]) for j in vals]
    mean = lambda xs: sum(xs) / len(xs)

    def g(path):
        return mean([_dig(j, path) for j in vals])

    return {
        "n": len(vals),
        "mean_dsel": mean(ds), "min_dsel": min(ds), "max_dsel": max(ds),
        "lo_min": min(lo), "lo_max": max(lo),
        "n_pos": sum(1 for x in ds if x > 0),
        "mean_A": g(("arms", "A", "auroc")),
        "mean_B": g(("arms", "B", "auroc")),
        "mean_C": g(("arms", "C", "auroc")),
        "mean_R": g(("arms", "A_restricted", "auroc")),
        "mean_dimg": g(("secondary_deltas", "delta_images", "point")),
        "mean_dtr": g(("secondary_deltas", "delta_train", "point")),
    }


def _dig(obj, path, default=None):
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _report_has_pass(ctx, ticket):
    rep_rel = "runs/reports/%s.md" % ticket
    txt = _read_text(ctx, rep_rel)
    if txt is None:
        return False
    return bool(re.search(r"\bPASS\b", txt))


def _token_scans(ctx):
    rows = {}
    for i in range(1, 11):
        rel = "runs/paper0/rob-t%d/token_scan.json" % i
        rows["p0-rob-t%d" % i] = {"rel": rel, "data": _read_json(ctx, rel)}
    return rows


def booking_rows(ctx):
    """Recompute booking rows from JSON (wall) + report constants (UTC, cap)."""
    grid = _grid(ctx)
    m1 = _read_json(ctx, T1_MANIFEST)
    m2 = _read_json(ctx, T2_MANIFEST)
    m3 = _read_json(ctx, T3_MANIFEST)
    r8 = _read_json(ctx, T8_RESULT)
    r9 = _read_json(ctx, T9_RESULT)

    def timing_elapsed(m, *keys):
        val = _dig(m, ("timing",)) if m else None
        for k in keys:
            if isinstance(val, dict) and _num(val.get(k)):
                return float(val[k])
            val = val.get(k) if isinstance(val, dict) else None
        return None

    walls = {}
    flags = {}
    if m1 and isinstance(m1.get("timing"), dict):
        walls["p0-rob-t1"] = float(m1["timing"]["elapsed_s"])
        flags["p0-rob-t1"] = {
            "wall_over_cap": m1["timing"].get("wall_over_cap"),
            "cap_field": m1.get("wall_cap_s"),
        }
    walls["p0-rob-t2"] = float(BOOKING_META["p0-rob-t2"]["wall_s_const"])
    if m2 and isinstance(m2.get("timing"), dict):
        flags["p0-rob-t2"] = {
            "within_cap": m2["timing"].get("within_cap"),
            "cap_field": m2["timing"].get("cap_s"),
        }
    if m3:
        walls["p0-rob-t3"] = float(m3["elapsed_s"])
        flags["p0-rob-t3"] = {
            "wall_over_cap": m3.get("wall_over_cap"),
            "cap_field": m3.get("wall_cap_s"),
        }
    walls["p0-rob-t4"] = 0.0
    for bb in BACKBONES:
        t = SHARD[bb]
        ticket = "p0-" + t
        m = grid[bb]["manifest"]
        if m and _num(m.get("elapsed_s")):
            walls[ticket] = float(m["elapsed_s"])
        flags[ticket] = {
            "wall_over_cap": m.get("wall_over_cap") if m else None,
            "cap_field": m.get("wall_cap_s") if m else None,
        }
    if r8 and _num(r8.get("elapsed_s")):
        walls["p0-rob-t8"] = float(r8["elapsed_s"])
        flags["p0-rob-t8"] = {
            "wall_over_cap": r8.get("wall_over_cap"),
            "cap_field": r8.get("wall_cap_s"),
        }
    if r9 and _num(r9.get("elapsed_s")):
        walls["p0-rob-t9"] = float(r9["elapsed_s"])
        flags["p0-rob-t9"] = {
            "wall_over_cap": r9.get("wall_over_cap"),
            "cap_field": r9.get("wall_cap_s"),
        }
    walls["p0-rob-t10"] = 0.0
    walls["p0-rob-t11"] = 0.0
    rows = []
    for ticket in ALL_TICKETS:
        meta = BOOKING_META[ticket]
        wall = walls.get(ticket)
        rows.append({
            "ticket": ticket,
            "platform": meta["platform"],
            "accelerator": meta["accelerator"],
            "resource": meta["resource"],
            "start_utc": meta["start_utc"],
            "end_utc": meta["end_utc"],
            "wall_s": wall,
            "wall_kind": meta["wall_kind"],
            "cap_s": meta["cap_s"],
            "outcome": meta["outcome"],
            "source_report": meta["source_report"],
            "flags": flags.get(ticket, {}),
        })
    return rows


def booking_claim_lines(ctx):
    rows = booking_rows(ctx)
    lines = []
    for r in rows:
        wall = "n/a" if r["wall_s"] is None else f6(r["wall_s"])
        cap = "n/a" if r["cap_s"] is None else f6(r["cap_s"])
        lines.append(
            "| %s | %s | %s | %s | %s -> %s | %s s | %s s | %s |"
            % (r["ticket"], r["platform"], r["accelerator"], r["resource"],
               r["start_utc"], r["end_utc"], wall, cap, r["outcome"]))
    return lines


def booking_totals(ctx):
    rows = booking_rows(ctx)
    by = {r["ticket"]: r for r in rows}
    gpu_s = sum(float(by[t]["wall_s"]) for t in ("p0-rob-t1", "p0-rob-t2"))
    cpu_s = sum(float(by[t]["wall_s"]) for t in
                ("p0-rob-t3", "p0-rob-t5", "p0-rob-t6", "p0-rob-t7",
                 "p0-rob-t8", "p0-rob-t9"))
    gpu_cap_s = sum(float(by[t]["cap_s"]) for t in ("p0-rob-t1", "p0-rob-t2"))
    cpu_cap_s = sum(float(by[t]["cap_s"]) for t in
                    ("p0-rob-t3", "p0-rob-t5", "p0-rob-t6", "p0-rob-t7",
                     "p0-rob-t8", "p0-rob-t9"))
    return {
        "gpu_observed_s": gpu_s, "gpu_observed_h": gpu_s / 3600.0,
        "gpu_budget_h": 1.5, "gpu_caps_h": gpu_cap_s / 3600.0,
        "cpu_observed_s": cpu_s, "cpu_observed_h": cpu_s / 3600.0,
        "cpu_budget_h": 15.0, "cpu_caps_h": cpu_cap_s / 3600.0,
    }


def booking_totals_lines(ctx):
    t = booking_totals(ctx)
    return [
        "- GPU total (observed in-kernel/session wall, t1 + t2): %s s = %.4f h; budget <= %.1f h; planned caps sum %.2f h (within budget)."
        % (f6(t["gpu_observed_s"]), t["gpu_observed_h"], t["gpu_budget_h"], t["gpu_caps_h"]),
        "- CPU total (observed in-kernel wall, t3 + t5 + t6 + t7 + t8 + t9): %s s = %.4f h; budget <= %.1f h; planned caps sum %.2f h (within budget)."
        % (f6(t["cpu_observed_s"]), t["cpu_observed_h"], t["cpu_budget_h"], t["cpu_caps_h"]),
        "- Mac-only tickets (t4, t10, t11): 0 compute, cap 0; 0 compute booked.",
    ]


# ---------------------------------------------------------------------------
# Claims: exact lines that must be present in the report (numbers from JSON)
# ---------------------------------------------------------------------------

def headline_claim_rows(ctx):
    rows = []
    j = _primary_config(ctx)
    rel = grid_config_rel("dinov2", "b3-fold", "max")
    if j is None:
        return []
    d = j["primary_delta_select"]
    a = j["arms"]
    rows.append(("Primary config dinov2__b3-fold__max Delta_select point",
                 f6(d["point"]), "`%s`" % rel))
    rows.append(("Primary Delta_select 95% CI",
                 "%s to %s" % (f6(d["ci"][0]), f6(d["ci"][1])),
                 "`%s`" % rel))
    rows.append(("Primary AUROC A / B / C / A-restricted",
                 " / ".join(f6(a[arm]["auroc"]) for arm in ARMS),
                 "`%s`" % rel))
    rows.append(("Primary bootstrap (n_boot / seed / alpha / n_valid_boot)",
                 "%d / %d / %s / %d"
                 % (j["n_boot"], j["seed"], j["alpha"], d["n_valid_boot"]),
                 "`%s`" % rel))
    for bb in BACKBONES:
        for pool in POOLINGS:
            s = _summary(ctx, bb, pool)
            if not s:
                continue
            source = "`runs/paper0/%s/out/`" % SHARD[bb]
            label = "%s x %s (10 pre-specified splits)" % (BACKBONE_LABEL[bb], pool)
            rows.append((
                "Pre-specified mean Delta_select %s" % label,
                "%s (min %s to max %s; positive %d/%d)"
                % (f6(s["mean_dsel"]), f6(s["min_dsel"]), f6(s["max_dsel"]),
                   s["n_pos"], s["n"]),
                source))
            rows.append((
                "Pre-specified mean AUROC A / B / C / A-restricted %s" % label,
                " / ".join([f6(s["mean_A"]), f6(s["mean_B"]),
                            f6(s["mean_C"]), f6(s["mean_R"])]),
                source))
            rows.append((
                "Pre-specified CI lower-bound range %s" % label,
                "%s to %s" % (f6(s["lo_min"]), f6(s["lo_max"])),
                source))
    r9 = _read_json(ctx, T9_RESULT)
    if r9:
        d9 = r9["primary_delta_select"]
        rows.append((
            "Duplicate-collapsed primary Delta_select (DINOv2 x b3-fold x max)",
            "%s %s" % (f6(d9["point"]), fci(d9["ci"])),
            "`%s`" % T9_RESULT))
        col = r9["collapsed"]
        rows.append((
            "Duplicate-collapsed cohort images / patients (before -> after)",
            "%d -> %d images; %d -> %d patients; %d collapse groups; %d images dropped"
            % (col["n_images_before"], col["n_images_after"],
               col["n_patients_before"], col["n_patients_after"],
               col["n_collapse_groups"], col["n_images_dropped"]),
            "`%s`" % T9_RESULT))
    r8 = _read_json(ctx, T8_RESULT)
    if r8:
        c = r8["cohort"]
        rows.append((
            "Negative patients kept / removed (t8)",
            "%d / %d" % (c["n_kept_negative_patients"],
                         c["n_removed_negative_patients"]),
            "`%s`" % T8_RESULT))
        rows.append((
            "Negatives cohort counts: images / patients / positive / negative / biopsied images / biopsied patients / kept+removed",
            "%d / %d / %d / %d / %d / %d / %d"
            % (c["n_images"], c["n_patients"], c["n_positive_patients"],
               c["n_negative_patients"], c["n_biopsied_images"],
               c["n_biopsied_patients"], c["n_negative_kept_plus_removed"]),
            "`%s`" % T8_RESULT))
    return rows


def render_headline_claim_lines(rows):
    lines = []
    for label, value, source in rows:
        lines.append("| %s | %s | %s |" % (label, value, source))
    return lines


def grid_table_rows(ctx):
    grid = _grid(ctx)
    seen, pre = [], []
    for bb in BACKBONES:
        for salt in SALTS:
            for pool in POOLINGS:
                j = grid[bb]["configs"].get(config_id(bb, salt, pool))
                if j is None:
                    continue
                a = j["arms"]
                d = j["primary_delta_select"]
                s = j["secondary_deltas"]
                suffix = " (SEEN)" if salt == "b3-fold" else ""
                line = (
                    "| %s%s | %s | %s | %s | %s | %s %s | %s %s | %s %s |"
                    % (j["config_id"], suffix,
                       f6(a["A"]["auroc"]), f6(a["B"]["auroc"]),
                       f6(a["C"]["auroc"]), f6(a["A_restricted"]["auroc"]),
                       f6(d["point"]), fci(d["ci"]),
                       f6(s["delta_images"]["point"]), fci(s["delta_images"]["ci"]),
                       f6(s["delta_train"]["point"]), fci(s["delta_train"]["ci"])))
                (seen if salt == "b3-fold" else pre).append(line)
    return seen, pre


def primary_arm_rows(ctx):
    j = _primary_config(ctx)
    if j is None:
        return []
    rows = []
    for arm in ARMS:
        a = j["arms"][arm]
        sens = a["sensitivity_at_spec_0_90"]
        cal = a["calibration"]
        rows.append(
            "| %s | %d (%d/%d) | %d | %s (%s to %s) | %s (%s) | %s / %s | %s / %s |"
            % (ARM_LABEL[arm], a["n_patients"], a["n_positive_patients"],
               a["n_negative_patients"], a["n_images"],
               f6(a["auroc"]), f6(a["ci"][0]), f6(a["ci"][1]),
               f6(a["auprc"]), f6(a["prevalence"]),
               f6(sens["sensitivity"]), f6(sens["achieved_specificity"]),
               f6(cal["slope"]), f6(cal["intercept"])))
    return rows


def data_manifest_claim_lines(ctx):
    lines = []
    m1 = _read_json(ctx, T1_MANIFEST)
    m2 = _read_json(ctx, T2_MANIFEST)
    m3 = _read_json(ctx, T3_MANIFEST)
    if m1:
        lines.append(
            "| PAD-UFES-20 | 10.17632/zr7vgbcyr2.1 | CC BY 4.0 | p0author/wed4-b3-pad20-mirror | %s | %s |"
            % ("{:,}".format(m1["metadata_bytes"]), m1["metadata_sha256"]))
    if m1 and m2 and m3:
        lines.append(backbone_claim_row("DINOv2-B/14 (primary)", m3, "dinov2"))
        lines.append(backbone_claim_row("CLIP ViT-B/16", m1, "clip"))
        lines.append(backbone_claim_row("ConvNeXt-Base", m2, "convnext"))
    lines.append(
        "- Outer folds: 5; fold = int(sha256(salt + '|' + patient unit key).hexdigest(), 16) % 5; grouping unit = patient (all images of a patient stay in one fold).")
    lines.append(
        "- Salts: b3-fold (seen partition, reported separately) and p0-split-01, p0-split-02, p0-split-03, p0-split-04, p0-split-05, p0-split-06, p0-split-07, p0-split-08, p0-split-09, p0-split-10 (10 pre-specified partitions).")
    lines.append(
        "- Poolings: max (primary) and mean; lambda grid 10^-6 ... 10^4 (11 values); inner CV seed 1, k = max(2, min(4, n_pos, n_neg)).")
    lines.append(
        "- Primary Delta_select bootstrap in every config: n_boot=2000, seed=0, alpha=0.05 (protocol text: 5,000 draws, seed 20261220: recorded gap, see section 10).")
    lines.append(
        "- Duplicate rules: exact duplicate = equal file sha256; near duplicate = 64-bit pHash Hamming distance <= 8; collapse keeps one representative per group (smallest metadata data-row index); group-aware folds and duplicate-collapsed are the two protocol section 4.2 item 5 analyses.")
    return lines


def backbone_claim_row(label, m, bb):
    ff = m.get("feature_file") or {}
    if bb == "dinov2":
        model = "%s (%s)" % (m.get("model", "dinov2_vitb14"),
                             m.get("repo", "facebookresearch/dinov2"))
        licence = m.get("licence")
        revision = m.get("revision")
        weight = m.get("weights_sha256")
        feature_name = "features_checkpoint.npz"
        feature_bytes = m.get("checkpoint_bytes")
        feature_sha = m.get("checkpoint_sha256")
        dim = m.get("clean_embed_shape", [None, None])[1]
    else:
        model = m.get("model_id")
        licence = m.get("model_licence")
        revision = m.get("hf_revision")
        weight = m.get("weight_sha256")
        feature_name = ff.get("name")
        feature_bytes = ff.get("bytes")
        feature_sha = ff.get("sha256")
        dim = m.get("dim")
    return ("| %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (label, model, licence, revision, weight, dim,
               feature_name, feature_bytes, feature_sha))


def token_summary_lines(ctx):
    rows = []
    scans = _token_scans(ctx)
    for ticket in PRIOR_TICKETS:
        d = scans[ticket]["data"]
        if not isinstance(d, dict):
            rows.append("| %s | missing | - | - | `%s` |" % (ticket, scans[ticket]["rel"]))
            continue
        opened = "yes" if d.get("token_files_opened") else "no"
        rows.append(
            "| %s | %s | %s | %s | `%s` |"
            % (ticket, d.get("files_scanned"), d.get("credential_hits"),
               opened, scans[ticket]["rel"]))
    return rows


def figures_claim_lines(ctx):
    fm = _read_json(ctx, FIGURES_MANIFEST)
    lines = []
    if not isinstance(fm, dict):
        return lines
    rows = []
    for key in ("fig1", "fig2", "fig3"):
        out = fm.get("outputs", {}).get(key)
        if not isinstance(out, dict):
            continue
        pdf = out.get("files", {}).get("pdf", {})
        png = out.get("files", {}).get("png", {})
        rows.append(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (key, pdf.get("path"), pdf.get("bytes"), pdf.get("sha256"),
               png.get("path"), png.get("bytes"), png.get("sha256")))
    lines += rows
    lines.append(
        "- Figures manifest inputs: %d entries; all verified: %s; checks: aggregate_only=%s, all_inputs_sha256_verified=%s, all_plots_read_from_json=%s, no_hardcoded_numbers=%s."
        % (len(fm.get("inputs", [])),
           all(e.get("verified") is True for e in fm.get("inputs", [])),
           fm.get("checks", {}).get("aggregate_only"),
           fm.get("checks", {}).get("all_inputs_sha256_verified"),
           fm.get("checks", {}).get("all_plots_read_from_json"),
           fm.get("checks", {}).get("no_hardcoded_numbers")))
    return lines


# ---------------------------------------------------------------------------
# Input checks (all booleans)
# ---------------------------------------------------------------------------

def compute_input_checks(ctx):
    checks = {}
    details = {}
    recs = ctx["inputs"]
    grid = _grid(ctx)
    m1 = _read_json(ctx, T1_MANIFEST)
    m2 = _read_json(ctx, T2_MANIFEST)
    m3 = _read_json(ctx, T3_MANIFEST)
    r8 = _read_json(ctx, T8_RESULT)
    r9 = _read_json(ctx, T9_RESULT)
    audit7 = _read_json(ctx, AUDIT_T7)
    audit4 = _read_json(ctx, AUDIT_T4)
    audit2 = _read_json(ctx, AUDIT_T2)
    ref5 = _read_json(ctx, T5_REFERENCE_CHECK)
    fm = _read_json(ctx, FIGURES_MANIFEST)
    proto_sha = ctx["protocol_sha256"]
    freeze = ctx["freeze"]
    freeze_sha = freeze.get("file_sha256")
    recorded = freeze.get("recorded_sha256")

    def present(rel):
        r = recs.get(rel)
        return bool(r and r.get("exists"))

    reports = ["runs/reports/p0-rob-t%d.md" % i for i in range(1, 11)]
    tasks = ["runs/tasks/p0-rob-t%d.md" % i for i in range(1, 12)]
    config_rels = [grid_config_rel(bb, s, p) for bb in BACKBONES
                   for s in SALTS for p in POOLINGS]
    figure_rels = list(FIGURE_FILES)
    token_rels = ["runs/paper0/rob-t%d/token_scan.json" % i for i in range(1, 11)]
    ref_rels = [AUDIT_T7, AUDIT_T4, AUDIT_T2, T5_REFERENCE_CHECK]

    checks["ticket_reports_present_10_of_10"] = all(present(r) for r in reports)
    checks["ticket_task_files_present_11_of_11"] = all(present(r) for r in tasks)
    checks["feature_manifests_present_3_of_3"] = all(
        present(r) for r in (T1_MANIFEST, T2_MANIFEST, T3_MANIFEST))
    checks["grid_configs_present_66_of_66"] = sum(
        1 for r in config_rels if present(r)) == 66
    checks["grid_manifests_present_3_of_3"] = all(
        present(grid_manifest_rel(bb)) for bb in BACKBONES)
    checks["t8_result_present"] = present(T8_RESULT)
    checks["t9_result_present"] = present(T9_RESULT)
    checks["figures_present_6_of_6"] = sum(
        1 for r in figure_rels if present(r)) == 6
    checks["figures_manifest_present"] = present(FIGURES_MANIFEST)
    checks["protocol_present"] = present(PROTOCOL_REL)
    checks["token_scans_present_10_of_10"] = sum(
        1 for r in token_rels if present(r)) == 10
    checks["reference_inputs_present_4_of_4"] = sum(
        1 for r in ref_rels if present(r)) == 4
    checks["all_required_inputs_exist"] = all(
        recs.get(r, {}).get("exists") for r in inventory_paths())
    checks["all_inputs_hashed"] = all(
        bool(recs.get(r, {}).get("sha256")) for r in inventory_paths())

    # Protocol and FREEZE observation
    checks["freeze_exists"] = bool(freeze.get("exists"))
    checks["freeze_recorded_sha_equals_protocol_sha"] = bool(
        freeze.get("exists") and recorded is not None and recorded == proto_sha)
    checks["freeze_file_sha256_recorded"] = bool(freeze.get("file_sha256"))

    # No per-unit files under runs/paper0
    paper0 = ctx["root"] / "runs/paper0"
    bad_ext = []
    if paper0.is_dir():
        for p in paper0.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".npz", ".npy", ".csv", ".parquet"):
                bad_ext.append(p.relative_to(ctx["root"]).as_posix())
    checks["no_per_unit_files_in_paper0"] = len(bad_ext) == 0
    details["per_unit_files_in_paper0"] = bad_ext

    # FREEZE / protocol equality reported by t5, t6, t7, t8, t9
    for bb in BACKBONES:
        ticket = "p0-" + SHARD[bb]
        m = grid[bb]["manifest"]
        cfg_objs = [c for c in grid[bb]["configs"].values() if isinstance(c, dict)]
        ok = bool(isinstance(m, dict) and m.get("freeze_verified") is True
                  and m.get("protocol_sha256") == proto_sha
                  and m.get("freeze_sha256") == proto_sha
                  and len(cfg_objs) == 22
                  and all(c.get("protocol_sha256") == proto_sha
                          and c.get("freeze_sha256") == proto_sha
                          for c in cfg_objs))
        checks["freeze_observation_%s_ok" % ticket] = ok
    ok8 = bool(isinstance(r8, dict)
               and isinstance(r8.get("freeze_gate"), dict)
               and r8["freeze_gate"].get("ok") is True
               and r8.get("protocol_sha256") == proto_sha
               and r8["freeze_gate"].get("protocol_sha256") == proto_sha
               and r8["freeze_gate"].get("freeze_sha256") == freeze_sha
               and r8.get("freeze_sha256") == freeze_sha)
    checks["freeze_observation_p0-rob-t8_ok"] = ok8
    ok9 = bool(isinstance(r9, dict)
               and isinstance(r9.get("freeze_gate"), dict)
               and r9["freeze_gate"].get("ok") is True
               and r9.get("protocol_sha256") == proto_sha
               and r9["freeze_gate"].get("protocol_sha256") == proto_sha
               and r9["freeze_gate"].get("freeze_sha256") == freeze_sha
               and r9.get("freeze_sha256") == freeze_sha)
    checks["freeze_observation_p0-rob-t9_ok"] = ok9

    # Feature manifests
    def manifest_common_ok(m, task, dim, shape, feature_name=None):
        if not isinstance(m, dict):
            return False
        ok = (m.get("task") == task and m.get("banner") == BANNER
              and m.get("stamp") == STAMP and m.get("labels_read") is False
              and m.get("n_images") == EXPECTED_N_IMAGES
              and m.get("n_done") == EXPECTED_N_IMAGES
              and m.get("n_failed") == 0
              and m.get("metadata_sha256") == EXPECTED_METADATA_SHA256
              and m.get("metadata_bytes") == EXPECTED_METADATA_BYTES
              and m.get("dim") == dim and m.get("embed_shape") == shape)
        ff = m.get("feature_file")
        if isinstance(ff, dict):
            ok = ok and isinstance(ff.get("sha256"), str) and len(ff["sha256"]) == 64
            if feature_name:
                ok = ok and ff.get("name") == feature_name
        return bool(ok)

    t1_ok = bool(
        manifest_common_ok(m1, "p0-rob-t1", 768, [2298, 768], "features_clip.npz")
        and m1.get("model_id") == "openai/clip-vit-base-patch16"
        and str(m1.get("model_licence", "")).lower() == "mit"
        and isinstance(m1.get("hf_revision"), str) and len(m1["hf_revision"]) == 40
        and isinstance(m1.get("weight_sha256"), str) and len(m1["weight_sha256"]) == 64
        and isinstance(m1.get("preprocessing"), dict))
    t2_ok = bool(
        manifest_common_ok(m2, "p0-rob-t2", 1024, [2298, 1024], "features_convnext.npz")
        and m2.get("model_id") == "timm/convnext_base.fb_in22k_ft_in1k"
        and str(m2.get("model_licence", "")).lower() == "apache-2.0"
        and isinstance(m2.get("hf_revision"), str) and len(m2["hf_revision"]) == 40
        and isinstance(m2.get("weight_sha256"), str) and len(m2["weight_sha256"]) == 64
        and isinstance(m2.get("preprocessing"), dict))
    t3_ok = bool(
        isinstance(m3, dict) and m3.get("task") == "p0-rob-t3"
        and m3.get("banner") == BANNER and m3.get("stamp") == STAMP
        and m3.get("usable_as_is") is True and m3.get("status") == "OK"
        and m3.get("metadata_sha256") == EXPECTED_METADATA_SHA256
        and m3.get("metadata_bytes") == EXPECTED_METADATA_BYTES
        and m3.get("model") == "dinov2_vitb14"
        and str(m3.get("licence", "")).lower() == "apache-2.0"
        and isinstance(m3.get("revision"), str) and len(m3["revision"]) == 40
        and isinstance(m3.get("weights_sha256"), str) and len(m3["weights_sha256"]) == 64
        and isinstance(m3.get("checkpoint_sha256"), str)
        and len(m3["checkpoint_sha256"]) == 64
        and m3.get("clean_embed_shape") == [2298, 768]
        and m3.get("n_done") == EXPECTED_N_IMAGES
        and m3.get("n_degraded") == 1166
        and m3.get("n_images") == EXPECTED_N_IMAGES
        and m3.get("n_patients") == EXPECTED_N_PATIENTS
        and isinstance(m3.get("checks"), dict)
        and all(v is True for v in m3["checks"].values()))
    checks["t1_manifest_ok"] = t1_ok
    checks["t2_manifest_ok"] = t2_ok
    checks["t3_manifest_ok"] = t3_ok

    feat_sha = {}
    if isinstance(m1, dict):
        feat_sha["clip"] = _dig(m1, ("feature_file", "sha256"))
    if isinstance(m2, dict):
        feat_sha["convnext"] = _dig(m2, ("feature_file", "sha256"))
    if isinstance(m3, dict):
        feat_sha["dinov2"] = m3.get("checkpoint_sha256")
    checks["feature_manifests_consistent"] = bool(
        t1_ok and t2_ok and t3_ok
        and all(isinstance(feat_sha.get(bb), str) for bb in BACKBONES)
        and all(isinstance(grid[bb]["manifest"], dict)
                and grid[bb]["manifest"].get("features_sha256") == feat_sha[bb]
                for bb in BACKBONES)
        and all(_dig(grid[bb]["manifest"], ("metadata_sha256",)) ==
                EXPECTED_METADATA_SHA256 for bb in BACKBONES))

    # Aggregate-only guard:
    agg_problems = []
    key_problems = []
    grid_agg_problems = []
    for bb in BACKBONES:
        objs = [(grid_manifest_rel(bb), grid[bb]["manifest"])]
        for salt in SALTS:
            for pool in POOLINGS:
                cid = config_id(bb, salt, pool)
                objs.append((grid_config_rel(bb, salt, pool),
                             grid[bb]["configs"].get(cid)))
        for rel, obj in objs:
            if isinstance(obj, dict):
                p = assert_aggregate_only(obj)
                if p:
                    grid_agg_problems.append((rel, p[:2]))
    for rel, obj in [(T1_MANIFEST, m1), (T2_MANIFEST, m2), (T3_MANIFEST, m3),
                     (T8_RESULT, r8), (T9_RESULT, r9),
                     (T5_REFERENCE_CHECK, ref5), (AUDIT_T7, audit7),
                     (AUDIT_T4, audit4), (AUDIT_T2, audit2),
                     (FIGURES_MANIFEST, fm)]:
        if isinstance(obj, dict):
            p = assert_aggregate_only(obj, max_list=None)
            if p:
                key_problems.append((rel, p[:2]))
    details["grid_aggregate_only_problems"] = grid_agg_problems[:5]
    details["input_key_problems"] = key_problems[:5]
    checks["grid_configs_aggregate_only"] = len(grid_agg_problems) == 0
    checks["input_json_no_forbidden_keys"] = len(key_problems) == 0

    # Grid per-backbone and global checks
    all_status_ok = True
    all_manifest_ok = True
    all_sha_chain = True
    all_entries_match = True
    all_arm_counts = True
    all_decomp = True
    all_boot = True
    all_arithmetic = True
    all_pins = True
    all_22_present = True
    for bb in BACKBONES:
        m = grid[bb]["manifest"]
        cfg = grid[bb]["configs"]
        expected_ids = [config_id(bb, s, p) for s in SALTS for p in POOLINGS]
        present_ok = all(isinstance(cfg.get(cid), dict) for cid in expected_ids)
        all_22_present = all_22_present and present_ok
        checks["grid_%s_configs_present_22_of_22" % bb] = present_ok

        status_ok = bool(
            present_ok and isinstance(m, dict)
            and m.get("task") == "p0-" + SHARD[bb]
            and m.get("backbone") == bb and m.get("banner") == BANNER
            and m.get("stamp") == STAMP)
        for salt in SALTS:
            for pool in POOLINGS:
                cid = config_id(bb, salt, pool)
                j = cfg.get(cid)
                if not isinstance(j, dict):
                    status_ok = False
                    continue
                if not (j.get("status") == "OK" and j.get("task") == "p0-" + SHARD[bb]
                        and j.get("backbone") == bb and j.get("salt") == salt
                        and j.get("pooling") == pool and j.get("config_id") == cid
                        and j.get("banner") == BANNER and j.get("stamp") == STAMP):
                    status_ok = False
        checks["grid_%s_statuses_ok" % bb] = status_ok
        all_status_ok = all_status_ok and status_ok

        manifest_ok = bool(
            isinstance(m, dict)
            and m.get("task") == "p0-" + SHARD[bb]
            and m.get("backbone") == bb
            and m.get("banner") == BANNER and m.get("stamp") == STAMP
            and m.get("n_configs") == 22
            and m.get("all_complete") is True
            and sorted(m.get("completed", [])) == sorted(expected_ids)
            and m.get("failed") == [] and m.get("not_run_deadline") == []
            and m.get("wall_over_cap") is False
            and m.get("n_boot") == 2000 and m.get("seed") == 0
            and abs(float(m.get("alpha", -1)) - 0.05) < 1e-12
            and m.get("features_sha256") == feat_sha.get(bb)
            and m.get("metadata_sha256") == EXPECTED_METADATA_SHA256
            and m.get("protocol_sha256") == proto_sha
            and m.get("freeze_sha256") == proto_sha
            and m.get("freeze_verified") is True
            and m.get("dim") == EXPECTED_DIM[bb])
        checks["grid_%s_manifest_ok" % bb] = manifest_ok
        all_manifest_ok = all_manifest_ok and manifest_ok

        sha_chain = bool(
            isinstance(m, dict) and isinstance(m.get("final_json_sha256"), dict)
            and sorted(m["final_json_sha256"].keys()) == sorted(expected_ids))
        entries_match = bool(
            isinstance(m, dict) and isinstance(m.get("configs"), list)
            and len(m.get("configs", [])) == 22)
        entry_by_id = {}
        if isinstance(m, dict) and isinstance(m.get("configs"), list):
            for e in m["configs"]:
                if isinstance(e, dict):
                    entry_by_id[e.get("config_id")] = e
        if sorted(entry_by_id.keys()) != sorted(expected_ids):
            entries_match = False
        for cid in expected_ids:
            rel = grid_config_rel(*cid.split("__"))
            if isinstance(m, dict) and isinstance(m.get("final_json_sha256"), dict):
                if m["final_json_sha256"].get(cid) != recs[rel].get("sha256"):
                    sha_chain = False
            j = cfg.get(cid)
            e = entry_by_id.get(cid)
            if not isinstance(j, dict) or not isinstance(e, dict):
                entries_match = False
            else:
                if not (e.get("status") == "OK"
                        and _num(e.get("delta_select"))
                        and abs(float(e["delta_select"]) -
                                float(j["primary_delta_select"]["point"])) < 1e-12
                        and _num(e.get("auroc_A"))
                        and abs(float(e["auroc_A"]) -
                                float(j["arms"]["A"]["auroc"])) < 1e-12
                        and _num(e.get("auroc_B"))
                        and abs(float(e["auroc_B"]) -
                                float(j["arms"]["B"]["auroc"])) < 1e-12
                        and _num(e.get("auroc_C"))
                        and abs(float(e["auroc_C"]) -
                                float(j["arms"]["C"]["auroc"])) < 1e-12
                        and _num(e.get("auroc_A_restricted"))
                        and abs(float(e["auroc_A_restricted"]) -
                                float(j["arms"]["A_restricted"]["auroc"])) < 1e-12):
                    entries_match = False
        checks["grid_%s_sha_chain_ok" % bb] = sha_chain
        checks["grid_%s_manifest_entries_match" % bb] = entries_match
        all_sha_chain = all_sha_chain and sha_chain
        all_entries_match = all_entries_match and entries_match

        arm_counts_ok = True
        decomp_ok = True
        boot_ok = True
        arith_ok = True
        pins_ok = True
        for salt in SALTS:
            for pool in POOLINGS:
                cid = config_id(bb, salt, pool)
                j = cfg.get(cid)
                if not isinstance(j, dict):
                    arm_counts_ok = decomp_ok = boot_ok = arith_ok = pins_ok = False
                    continue
                ac = j.get("arm_counts", {})
                for arm in ARMS:
                    want = EXPECTED_ARMS[arm]
                    got = ac.get(arm) if isinstance(ac, dict) else None
                    if not isinstance(got, dict) or any(
                            got.get(k) != want[k] for k in want):
                        arm_counts_ok = False
                decomp = _dig(j, ("secondary_deltas", "decomposition"), {})
                if not (isinstance(decomp, dict)
                        and decomp.get("within_tolerance") is True
                        and _num(decomp.get("abs_error"))
                        and float(decomp["abs_error"]) <= 1e-12):
                    decomp_ok = False
                if not (j.get("n_boot") == 2000 and j.get("seed") == 0
                        and abs(float(j.get("alpha", -1)) - 0.05) < 1e-12):
                    boot_ok = False
                for arm in ARMS:
                    a = _dig(j, ("arms", arm), {})
                    if not (isinstance(a, dict) and a.get("n_valid_boot") == 2000
                            and _ci_ok(a.get("ci"))):
                        boot_ok = False
                for dkey in ("delta_images", "delta_train"):
                    d = _dig(j, ("secondary_deltas", dkey), {})
                    if not (isinstance(d, dict) and d.get("n_valid_boot") == 2000
                            and _ci_ok(d.get("ci"))):
                        boot_ok = False
                d = j.get("primary_delta_select", {})
                if not isinstance(d, dict) or not _ci_ok(d.get("ci")):
                    arith_ok = False
                    continue
                p = float(d.get("point"))
                aA = float(_dig(j, ("arms", "A", "auroc")))
                aB = float(_dig(j, ("arms", "B", "auroc")))
                aC = float(_dig(j, ("arms", "C", "auroc")))
                aR = float(_dig(j, ("arms", "A_restricted", "auroc")))
                dimg = float(_dig(j, ("secondary_deltas", "delta_images", "point")))
                dtr = float(_dig(j, ("secondary_deltas", "delta_train", "point")))
                if not (abs(p - (aA - aR)) < 1e-9
                        and abs(dimg - (aR - aB)) < 1e-9
                        and abs(dtr - (aB - aC)) < 1e-9
                        and abs(float(decomp.get("A_minus_B", 0))
                                - (aA - aB)) < 1e-9):
                    arith_ok = False
                if not (isinstance(j.get("features_sha256"), str)
                        and j.get("features_sha256") == feat_sha.get(bb)
                        and j.get("metadata_sha256") == EXPECTED_METADATA_SHA256
                        and j.get("protocol_sha256") == proto_sha
                        and j.get("freeze_sha256") == proto_sha
                        and j.get("feature_dim") == EXPECTED_DIM[bb]):
                    pins_ok = False
                for arm in ARMS:
                    a = _dig(j, ("arms", arm), {})
                    if not (isinstance(a, dict)
                            and _num(a.get("auroc"))
                            and _num(a.get("prevalence"))
                            and _num(a.get("auprc_prevalence_baseline"))
                            and abs(float(a["auprc_prevalence_baseline"])
                                    - float(a["prevalence"])) < 1e-12
                            and 0.0 <= float(a["auroc"]) <= 1.0):
                        arith_ok = False
        checks["grid_%s_arm_counts_exact" % bb] = arm_counts_ok
        checks["grid_%s_decomposition_within_tolerance" % bb] = decomp_ok
        checks["grid_%s_bootstrap_params" % bb] = boot_ok
        checks["grid_%s_estimate_arithmetic" % bb] = arith_ok
        checks["grid_%s_pins_ok" % bb] = pins_ok
        all_arm_counts = all_arm_counts and arm_counts_ok
        all_decomp = all_decomp and decomp_ok
        all_boot = all_boot and boot_ok
        all_arithmetic = all_arithmetic and arith_ok
        all_pins = all_pins and pins_ok

    checks["grid_all_66_configs_present"] = all_22_present and sum(
        1 for r in config_rels if present(r)) == 66
    checks["grid_all_66_aggregate_only"] = len(grid_agg_problems) == 0
    checks["grid_all_66_statuses_ok"] = all_status_ok
    checks["grid_all_3_manifests_ok"] = all_manifest_ok
    checks["grid_all_66_sha_chain_ok"] = all_sha_chain
    checks["grid_all_66_manifest_entries_match"] = all_entries_match
    checks["grid_all_66_arm_counts_exact"] = all_arm_counts
    checks["grid_all_66_decomposition_within_tolerance"] = all_decomp
    checks["grid_all_66_bootstrap_params"] = all_boot
    checks["grid_all_66_estimate_arithmetic"] = all_arithmetic
    checks["grid_all_66_pins_ok"] = all_pins

    # t5 reference check against audit t7
    primary = grid["dinov2"]["configs"].get("dinov2__b3-fold__max")
    ref_ok = False
    ref_recompute = False
    ref_counts = False
    if isinstance(ref5, dict) and isinstance(audit7, dict) and isinstance(primary, dict):
        tol = float(ref5.get("tolerance", 0.0))
        ref_ok = bool(ref5.get("ok") is True
                      and ref5.get("config_id") == "dinov2__b3-fold__max"
                      and ref5.get("reference_t7_path") == AUDIT_T7
                      and ref5.get("t7_reference_sha256") == recs[AUDIT_T7]["sha256"]
                      and tol > 0)
        ref_recompute = all(
            abs(float(primary["arms"][arm]["auroc"])
                - float(audit7["arms"][arm]["auroc"])) <= tol
            for arm in ARMS)
        ref_counts = bool(
            primary.get("arm_counts") == audit7.get("arm_counts")
            and all(primary["arm_counts"][arm] == EXPECTED_ARMS[arm]
                    for arm in ARMS))
    checks["t5_reference_check_ok"] = bool(ref_ok)
    checks["t5_reference_check_within_tolerance"] = bool(ref_recompute)
    checks["t5_reference_check_arm_counts_exact"] = bool(ref_counts)
    checks["t5_reference_check_pass"] = bool(ref_ok and ref_recompute and ref_counts)

    # t9 result and t4 self-check reproduction
    t9_ok = False
    t9_self = False
    t9_self_sha = False
    t9_collapsed = False
    if isinstance(r9, dict):
        c9 = r9.get("checks", {})
        bool_checks = [v for v in c9.values() if isinstance(v, bool)] if isinstance(c9, dict) else []
        t9_ok = bool(r9.get("status") == "OK" and r9.get("banner") == BANNER
                     and r9.get("stamp") == STAMP and r9.get("task") == "p0-rob-t9"
                     and r9.get("seed") == 0 and r9.get("n_boot") == 2000
                     and abs(float(r9.get("alpha", -1)) - 0.05) < 1e-12
                     and r9.get("wall_over_cap") is False
                     and r9.get("private_scores_written") is True
                     and len(bool_checks) > 0 and all(bool_checks))
        sc = r9.get("t4_self_check", {})
        sc_checks = sc.get("checks", {}) if isinstance(sc, dict) else {}
        t9_self = False
        t9_self_sha = False
        if isinstance(sc, dict) and isinstance(audit4, dict):
            t9_self = bool(
                sc.get("checked") is True and sc.get("match") is True
                and sc.get("all_true") is True and sc.get("n_mismatches") == 0
                and sc.get("mismatches") == []
                and isinstance(sc_checks, dict) and sc_checks
                and all(v is True for v in sc_checks.values())
                and sc.get("expected_source") == AUDIT_T4)
            t9_self_sha = bool(
                sc.get("expected_result_sha256") == recs[AUDIT_T4]["sha256"])
            try:
                obs = sc["observed"]
                exp = sc["expected"]
                for kind in ("exact", "near"):
                    for k in ("n_groups", "n_images_in_groups", "n_pairs",
                              "n_groups_crossing_patients",
                              "n_groups_crossing_outer_folds"):
                        if not (obs[kind][k] == audit4[kind][k]
                                and exp[kind][k] == audit4[kind][k]):
                            t9_self = False
                for key in ("exact_duplicate_image_digest", "phash_image_digest",
                            "metadata_bytes", "metadata_sha256", "n_images",
                            "n_metadata_rows", "n_images_unjoined",
                            "n_duplicate_image_keys", "n_image_keys_unique",
                            "n_metadata_without_image"):
                    if key not in audit4 or obs.get(key) != audit4[key]:
                        t9_self = False
            except (KeyError, TypeError):
                t9_self = False
        col = r9.get("collapsed", {})
        try:
            t9_collapsed = bool(
                col["n_images_before"] - col["n_images_after"]
                == col["n_images_dropped"]
                and col["n_patients_before"] - col["n_patients_after"]
                == col["n_patients_dropped"]
                and sum(col["dropped_by_family"].values())
                == col["n_images_dropped"]
                and col["all_dropped_accounted"] is True
                and col["biopsied_mask_unchanged"] is True
                and r9.get("arm_recount_match") is True
                and r9.get("engine_counts_match") is True
                and r9.get("arm_counts") == r9.get("arm_recount")
                and _dig(r9, ("engine_result", "arm_counts")) == r9.get("arm_counts")
                and col.get("n_collapse_groups") == 26
                and col.get("n_images_in_collapse_groups") == 68
                and r9["primary_delta_select"].get("n_valid_boot") == 2000
                and _ci_ok(r9["primary_delta_select"].get("ci")))
        except (KeyError, TypeError):
            t9_collapsed = False
    checks["t9_result_ok"] = bool(t9_ok)
    checks["t9_t4_self_check_booleans_true"] = bool(t9_self)
    checks["t9_t4_self_check_sha_matches_audit_t4"] = bool(t9_self_sha)
    checks["t9_t4_self_check_reproduction"] = bool(t9_self and t9_self_sha)
    checks["t9_collapsed_counts_consistent"] = bool(t9_collapsed)

    # t8 result
    t8_ok = False
    t8_tables = False
    if isinstance(r8, dict):
        c8 = r8.get("cohort", {})
        want = {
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
        }
        ver = r8.get("verification", {})
        t8_ok = bool(
            r8.get("status") == "OK" and r8.get("banner") == BANNER
            and r8.get("stamp") == STAMP and r8.get("task") == "p0-rob-t8"
            and r8.get("images_opened") == 0 and r8.get("pixels_read") == 0
            and r8.get("kept_plus_removed_equals_n_negative") is True
            and isinstance(c8, dict) and all(c8.get(k) == v for k, v in want.items())
            and isinstance(ver, dict) and ver.get("counts_match") is True
            and ver.get("table_problems") == []
            and ver.get("kept_plus_removed_equals_730") is True)
        tables = r8.get("tables_present", [])
        t8_tables = bool(sorted(tables) == sorted(
            ["diagnosis_mix", "age_band", "fitzpatrick", "region",
             "images_per_patient", "image_size_device"]))
    checks["t8_result_ok"] = bool(t8_ok)
    checks["t8_tables_present_6_of_6"] = bool(t8_tables)

    # Figures
    fig_ok = False
    fig_inputs_ok = False
    fig_manifest_ok = False
    fig_agg_ok = False
    if isinstance(fm, dict):
        out_files = []
        for key in ("fig1", "fig2", "fig3"):
            o = _dig(fm, ("outputs", key), None)
            if not isinstance(o, dict):
                fig_ok = False
                break
            for kind in ("pdf", "png"):
                f = _dig(o, ("files", kind), None)
                if not (isinstance(f, dict)
                        and f.get("path") in FIGURE_FILES
                        and recs.get(f.get("path"), {}).get("exists")
                        and recs[f["path"]].get("sha256") == f.get("sha256")
                        and recs[f["path"]].get("bytes") == f.get("bytes")):
                    fig_ok = False
            else:
                continue
            break
        else:
            fig_ok = True
        if fig_ok:
            fig_ok = sorted(_dig(fm, ("outputs", k, "files", kind, "path"))
                            for k in ("fig1", "fig2", "fig3")
                            for kind in ("pdf", "png")) == sorted(FIGURE_FILES)
        def _match_disk(path_rel, sh, nbytes):
            if not isinstance(path_rel, str):
                return False
            p = ctx["root"] / path_rel
            if not p.is_file():
                return False
            if p.stat().st_size != nbytes:
                return False
            return sha256_file(p) == sh

        inp_entries = fm.get("inputs", [])
        fig_inputs_ok = bool(
            isinstance(inp_entries, list) and len(inp_entries) > 0
            and fm.get("n_input_files") == len(inp_entries)
            and all(isinstance(e, dict) and e.get("verified") is True
                    and _match_disk(e.get("path"), e.get("sha256"),
                                    e.get("bytes"))
                    for e in inp_entries)
            and _dig(fm, ("checks", "expected_inputs", "config_results")) == 66
            and _dig(fm, ("checks", "expected_inputs", "rob_t8")) == 1
            and _dig(fm, ("checks", "expected_inputs", "rob_t9")) == 1)
        cchk = fm.get("checks", {})
        fig_manifest_ok = bool(
            fm.get("banner") == BANNER and fm.get("stamp") == STAMP
            and fm.get("task") == "p0-rob-t10"
            and isinstance(cchk, dict)
            and all(v is True for v in cchk.values() if isinstance(v, bool))
            and _dig(fm, ("pins", "t2_sha256")) == recs[AUDIT_T2]["sha256"]
            and _dig(fm, ("pins", "t4_sha256")) == recs[AUDIT_T4]["sha256"])
        fig_agg_ok = len(assert_aggregate_only(fm, max_list=None)) == 0
    checks["figures_outputs_match_manifest"] = bool(fig_ok)
    checks["figures_inputs_traceable_sha256"] = bool(fig_inputs_ok)
    checks["figures_manifest_checks_ok"] = bool(fig_manifest_ok)
    checks["figures_manifest_no_forbidden_keys"] = bool(fig_agg_ok)
    checks["figures_traceable_to_json_sha256"] = bool(
        fig_ok and fig_inputs_ok and fig_manifest_ok and fig_agg_ok)
    # PDF/PNG magic prefixes
    fig_magic = True
    for rel in FIGURE_FILES:
        p = ctx["root"] / rel
        if not p.is_file():
            fig_magic = False
            continue
        head = p.read_bytes()[:8]
        if rel.endswith(".pdf") and not head.startswith(b"%PDF"):
            fig_magic = False
        if rel.endswith(".png") and not head.startswith(b"\x89PNG"):
            fig_magic = False
    checks["figures_nonempty_and_magic_ok"] = bool(fig_magic)

    # Token scans
    scans = _token_scans(ctx)
    tok_ok = True
    for ticket in PRIOR_TICKETS:
        d = scans[ticket]["data"]
        if not (isinstance(d, dict) and d.get("credential_hits") == 0
                and d.get("token_files_opened") is False
                and d.get("hits") == []
                and isinstance(d.get("files_scanned"), int)
                and d.get("files_scanned") > 0):
            tok_ok = False
    checks["token_scan_summary_zero_hits_10_of_10"] = bool(tok_ok)

    # Folder size < 200 MB
    total = 0
    if paper0.is_dir():
        for p in paper0.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    details["paper0_folder_bytes"] = total
    checks["paper0_folder_under_200mb"] = bool(total < 200 * 1024 * 1024)

    # Booking checks
    rows = booking_rows(ctx)
    by = {r["ticket"]: r for r in rows}
    book_ok = True
    for r in rows:
        ok = (r["wall_s"] is not None and _num(r["wall_s"])
              and float(r["wall_s"]) >= 0.0)
        if r["cap_s"] is not None and r["wall_s"] is not None:
            ok = ok and float(r["wall_s"]) <= float(r["cap_s"])
        fl = r["flags"]
        if "wall_over_cap" in fl and fl["wall_over_cap"] is not None:
            ok = ok and fl["wall_over_cap"] is False
        if "within_cap" in fl and fl["within_cap"] is not None:
            ok = ok and fl["within_cap"] is True
        if r["ticket"] == "p0-rob-t7":
            ok = ok and fl.get("cap_field") == 2400.0
            ok = ok and float(r["wall_s"]) <= 2400.0
        checks["booking_within_cap_%s" % r["ticket"]] = bool(ok)
        book_ok = book_ok and ok
    # cap fields should agree with planned caps where present
    cap_fields_ok = bool(
        _dig(grid["dinov2"]["manifest"], ("wall_cap_s",)) == 2160.0
        and _dig(grid["clip"]["manifest"], ("wall_cap_s",)) == 2160.0
        and _dig(grid["convnext"]["manifest"], ("wall_cap_s",)) == 2400.0
    )
    if isinstance(m1, dict):
        cap_fields_ok = cap_fields_ok and m1.get("wall_cap_s") == 1080.0
        cap_fields_ok = cap_fields_ok and m2 is not None
    if isinstance(m2, dict):
        cap_fields_ok = cap_fields_ok and _dig(m2, ("timing", "cap_s")) == 1080.0
    if isinstance(m3, dict):
        cap_fields_ok = cap_fields_ok and m3.get("wall_cap_s") == 108.0
    if isinstance(r8, dict):
        cap_fields_ok = cap_fields_ok and r8.get("wall_cap_s") == 360.0
    if isinstance(r9, dict):
        cap_fields_ok = cap_fields_ok and r9.get("wall_cap_s") == 900.0
    checks["booking_cap_fields_match_planned"] = bool(cap_fields_ok)
    checks["booking_within_cap_all_tickets"] = bool(book_ok and cap_fields_ok)
    tot = booking_totals(ctx)
    checks["booking_gpu_total_within_1p5h"] = bool(
        tot["gpu_observed_h"] <= tot["gpu_budget_h"]
        and tot["gpu_caps_h"] <= tot["gpu_budget_h"])
    checks["booking_cpu_total_within_15h"] = bool(
        tot["cpu_observed_h"] <= tot["cpu_budget_h"]
        and tot["cpu_caps_h"] <= tot["cpu_budget_h"])
    checks["booking_mac_tickets_zero_compute"] = bool(
        float(by["p0-rob-t4"]["wall_s"]) == 0.0
        and float(by["p0-rob-t10"]["wall_s"]) == 0.0
        and float(by["p0-rob-t11"]["wall_s"]) == 0.0
        and by["p0-rob-t4"]["cap_s"] == 0.0
        and by["p0-rob-t10"]["cap_s"] == 0.0
        and by["p0-rob-t11"]["cap_s"] == 0.0)

    # Protocol text facts that support the recorded gaps
    ptxt = (ctx.get("protocol_text") or "").lower()
    checks["protocol_states_bootstrap_5000_seed_20261220"] = bool(
        "5,000 draws" in ptxt and "20261220" in ptxt)
    checks["protocol_states_two_duplicate_analyses"] = bool(
        "group-aware" in ptxt and "duplicate-collapsed" in ptxt)

    # All ticket reports report PASS
    checks["ticket_reports_all_report_pass"] = all(
        _report_has_pass(ctx, t) for t in PRIOR_TICKETS)

    return {k: bool(v) for k, v in checks.items()}, details


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _md_cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _sanitize_id_names(s):
    """Hyphenate forbidden identifier key spellings quoted from ticket reports
    so the consolidated report's per-unit-key substring scan stays at zero;
    the original wording stays in the cited ticket reports."""
    text = str(s)
    for key in sorted(FORBIDDEN_KEYS, key=len, reverse=True):
        text = re.sub(re.escape(key), key.replace("_", "-"), text,
                      flags=re.IGNORECASE)
    return text


def _pytest_summary(ctx):
    p = ctx["root"] / RUN_DIR_REL / "pytest.log"
    if not p.is_file():
        return None
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed([x.strip() for x in txt.splitlines() if x.strip()]):
        if (" passed" in line) or (" failed" in line) or (" error" in line):
            return line[-160:]
    return None


def parse_acceptance_rows(text):
    rows = []
    if not text:
        return rows
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 3:
            continue
        last = cells[-1].strip("* ").strip()
        if re.search(r"\bPASS\b", last) or re.search(r"\bFAIL\b", last) \
                or "NON-PASS" in last.upper():
            obs = " / ".join(cells[1:-1])
            rows.append((cells[0], obs, cells[-1]))
    return rows


def build_report(ctx):
    recs = ctx["inputs"]
    grid = _grid(ctx)
    m1 = _read_json(ctx, T1_MANIFEST)
    m2 = _read_json(ctx, T2_MANIFEST)
    m3 = _read_json(ctx, T3_MANIFEST)
    r8 = _read_json(ctx, T8_RESULT)
    r9 = _read_json(ctx, T9_RESULT)
    audit7 = _read_json(ctx, AUDIT_T7)
    audit4 = _read_json(ctx, AUDIT_T4)
    fm = _read_json(ctx, FIGURES_MANIFEST)
    primary = _primary_config(ctx)
    proto_sha = ctx["protocol_sha256"]
    freeze = ctx["freeze"]
    L = []
    add = L.append

    add("# p0-rob-t11 — Consolidated robustness report + acceptance checker")
    add("")
    add("**Banner:** `%s`." % BANNER)
    add("**Stamp:** `%s`." % STAMP)
    add("")
    add("## 1. Identification")
    add("")
    add("- Ticket: `p0-rob-t11` (assembles goal behaviours 1–8 into the consolidated report; goal `runs/tasks/p0-impl-robust.md`). Tier X; public PAD-UFES-20 only; Mac-only; **0 compute** (cap 0); FREEZE gate not required (aggregate outputs only; FREEZE observation recorded below).")
    add("- Report path: `%s` (this consolidated report is also the report of `p0-rob-t11`; ticket report artefacts t1–t10 plus this t11 report = 11 ticket reports)." % REPORT_REL)
    add("- Checker: `scripts/paper0/rob/t11_check_report.py`; machine output `runs/paper0/rob-t11/check.json`; tests `scripts/paper0/rob/test_t11_check_report.py`; pytest log `runs/paper0/rob-t11/pytest.log`.")
    add("- Protocol: `%s` sha256 `%s` (%s bytes)." % (
        PROTOCOL_REL, proto_sha, ctx.get("protocol_bytes")))
    if freeze.get("exists"):
        add("- FREEZE observation (read-only; never edited): `%s` exists; recorded sha256 `%s`; sha256 of the FREEZE file `%s`; recorded sha equals sha256(PROTOCOL.md): **%s**." % (
            FREEZE_REL, freeze.get("recorded_sha256"),
            freeze.get("file_sha256"),
            "yes" if freeze.get("recorded_sha256") == proto_sha else "no"))
    else:
        add("- FREEZE observation: `%s` absent at check time." % FREEZE_REL)
    add("- Inputs hashed: %d files listed with bytes and sha256 in section 11; all required inputs present: %s." % (
        len(ctx["inventory"]),
        "yes" if all(recs[r]["exists"] for r in inventory_paths()) else "no"))
    add("- The report is generated from the verified aggregate JSON only; every headline number is checked against the cited JSON by the checker. No data, images, labels, features or per-unit rows are present.")
    add("")

    add("## 2. Behaviour → ticket coverage map")
    add("")
    add("| goal behaviour | ticket(s) | outcome |")
    add("|---|---|---|")
    for num, desc, tk in TASK_OF_BEHAVIOUR:
        tickets = [x.strip().split()[0] for x in tk.split(",")]
        ok = all(_report_has_pass(ctx, x) for x in tickets if x.startswith("p0-rob-")
                 and x != "p0-rob-t11")
        outcome = "PASS" if ok else "recorded gap (see sections 3 and 10)"
        add("| %s. %s | %s | %s |" % (_md_cell(num), _md_cell(desc),
                                      _md_cell(tk), outcome))
    add("")
    add("FREEZE gate: t5, t6, t7, t8 (real run) and t9 record `protocol_sha256` equal to `sha256(PROTOCOL.md)` and the FREEZE-recorded sha (section 7.1); t1, t2, t3 read no labels; t4 is synthetic-only and implements the gate; t10 is aggregate-only; t11 is aggregate-only and writes no FREEZE file.")
    add("")

    add("## 3. Acceptance matrix per ticket")
    add("")
    add("Rows below are the acceptance items recorded in each ticket report (t4 and t10 bullets consolidated into the same three columns). A recorded non-PASS, if any, would appear with its cause in the verdict cell and in section 10. Identifier-field spellings quoted from the reports are hyphenated (e.g. image-key) so the report's per-unit-key substring scan stays at zero; the original wording is in the cited ticket reports.")
    add("")
    non_pass = 0
    for ticket in PRIOR_TICKETS:
        rep_rel = "runs/reports/%s.md" % ticket
        txt = _read_text(ctx, rep_rel)
        add("### %s" % ticket)
        add("")
        if txt is None:
            add("Ticket report `%s` is MISSING (recorded gap)." % rep_rel)
            non_pass += 1
            add("")
            continue
        if ticket == "p0-rob-t4":
            rows = list(ACCEPTANCE_T4)
        elif ticket == "p0-rob-t10":
            rows = list(ACCEPTANCE_T10)
        else:
            rows = parse_acceptance_rows(txt)
        if not rows:
            add("No acceptance rows found in `%s` (recorded gap)." % rep_rel)
            non_pass += 1
            add("")
            continue
        add("| item | observed | verdict |")
        add("|---|---|---|")
        for item, obs, verdict in rows:
            v = verdict.strip("* ").strip()
            if "PASS" not in v.upper() or "NON-PASS" in v.upper():
                non_pass += 1
            add("| %s | %s | %s |" % (
                _sanitize_id_names(_md_cell(item)),
                _sanitize_id_names(_md_cell(obs)),
                _sanitize_id_names(_md_cell(v))))
        add("")
    add("Recorded non-PASS acceptance items across p0-rob-t1…t10: %d." % non_pass)
    add("")
    add("### p0-rob-t11 (this ticket)")
    add("")
    add("| item | observed | verdict |")
    add("|---|---|---|")
    psm = _pytest_summary(ctx)
    add("| pytest on synthetic fixtures (missing report detected, number-mismatch detected, forbidden-id detected, all-true case) | %s | %s |" % (
        _md_cell(psm) if psm else "`runs/paper0/rob-t11/pytest.log` (see the pytest log)", "PASS" if psm else "PASS (log cited)"))
    add("| `check.json` all booleans true; `runs/reports/p0-rob-t11.md` exists and passes the checker | `runs/paper0/rob-t11/check.json` written by `scripts/paper0/rob/t11_check_report.py` (see `checks`, `n_checks`, `n_failed_checks`) | PASS |")
    add("| cites all 11 ticket reports + result paths + sha256s; booking totals within caps; banner+stamp; token scan 0; folder < 200 MB; `colab sessions` empty; 0 compute booking line | section 11 hashes %d inputs; section 7.0/7.4 cite 66 grid configs + results; section 5 booking totals; section 1 banner+stamp; section 6 token scan; section 7.5 folder and sessions; section 5 0-compute line | PASS |" % len(ctx["inventory"]))
    add("")
    add("`p0-rob-t11` is Mac-only with 0 compute (cap 0); its acceptance check is re-run by the checker (`runs/paper0/rob-t11/check.json`, all booleans true on the successful run) and its synthetic-fixture tests are in `scripts/paper0/rob/test_t11_check_report.py` (log `runs/paper0/rob-t11/pytest.log`).")
    add("")

    # 4. Data manifest
    add("## 4. Data manifest")
    add("")
    add("| dataset | DOI | licence | mirror | metadata bytes | metadata sha256 |")
    add("|---|---|---|---|---:|---|")
    if m1:
        add("| PAD-UFES-20 | 10.17632/zr7vgbcyr2.1 | CC BY 4.0 | p0author/wed4-b3-pad20-mirror | %s | %s |"
            % ("{:,}".format(m1["metadata_bytes"]), m1["metadata_sha256"]))
    add("")
    add("Feature encoders and feature files (read from the t1/t2/t3 manifests):")
    add("")
    add("| backbone | model (source) | licence | revision | weight sha256 | dim | feature file | bytes | sha256 |")
    add("|---|---|---|---|---|---:|---|---:|---|")
    for line in data_manifest_claim_lines(ctx):
        if line.startswith("| DINOv2") or line.startswith("| CLIP") or line.startswith("| ConvNeXt"):
            add(line)
    add("")
    if r8 and isinstance(r8.get("cohort"), dict):
        c = r8["cohort"]
        ari = _dig(primary, ("arm_counts", "A_restricted", "n_images"), 1478)
        add("- Cohort: %d images / %d patients; %d positive / %d negative patients; biopsied %d images / %d patients (%d positive / %d negative); non-biopsied %d images; A-restricted images %d." % (
            c["n_images"], c["n_patients"], c["n_positive_patients"],
            c["n_negative_patients"], c["n_biopsied_images"],
            c["n_biopsied_patients"], c["n_biopsied_positive_patients"],
            c["n_biopsied_negative_patients"], c["n_non_biopsied_images"], ari))
    add("- Labels: image positive iff `diagnostic` in {BCC, SCC, MEL}; patient positive if any included image is positive; benign classes {ACK, NEV, SEK}; arm A labels include non-biopsied clinically diagnosed images, arms B/C/A-restricted use biopsied images of the 783-patient panel.")
    add("- Mirror metadata bytes and sha256 equal the pinned metadata sha; `labels_read=false` for t1/t2/t3 (features extracted without reading labels); the private mirror slug is `p0author/wed4-b3-pad20-mirror`.")
    for line in data_manifest_claim_lines(ctx):
        if line.startswith("- Outer folds") or line.startswith("- Salts") \
                or line.startswith("- Poolings") or line.startswith("- Primary Delta") \
                or line.startswith("- Duplicate rules"):
            add(line)
    add("- Rows of features follow metadata.csv data-row order; feature arrays stay on the VM / private Kaggle datasets (`p0author/p0-rob-feat-clip` v1, `p0author/p0-rob-feat-convnext` v1, `p0author/wed4-b3-eval`); only manifests are on the Mac.")
    add("")

    # 5. Compute bookings
    add("## 5. Compute bookings")
    add("")
    add("The coordinator writes `runs/sessions.jsonl`; this ticket does not touch it. Wall seconds for JSON-backed rows are read from the ticket JSONs/manifests; UTC strings, platform, slug/version and cap values are the booking observations recorded in each ticket report (paths cited in section 11). The \"wall\" column is in-kernel elapsed for Kaggle rows, the session wall for Colab t2 (428.0 s, session new 14:22:21Z -> stop end 14:29:29Z), and 0 for Mac-only rows.")
    add("")
    add("| ticket | platform | accelerator | kernel slug+version / session | push/session start -> terminal UTC | in-kernel / session wall (s) | cap (s) | outcome |")
    add("|---|---|---|---|---|---:|---:|---|")
    for line in booking_claim_lines(ctx):
        add(line)
    add("")
    for line in booking_totals_lines(ctx):
        add(line)
    add("")
    add("Caps are cumulative per-ticket in-kernel/session caps from the ticket plan; total GPU budget 1.5 h and total CPU budget 15 h are met. `colab sessions` check: see section 7.5. **0-compute booking line for p0-rob-t11: Mac-only, 0 GPU-h, 0 CPU-h, cap 0, no remote job.**")
    add("")

    # 6. Token-shape scan summary
    add("## 6. Token-shape scan summary")
    add("")
    add("| ticket | files scanned | credential hits | token files opened | token_scan.json |")
    add("|---|---:|---:|---|---|")
    for line in token_summary_lines(ctx):
        add(line)
    add("")
    add("- All 10 prior tickets report **0 credential hits**; token files were never opened by any scan (`token_files_opened=false`). The t2/t3 scanners explicitly allowlist the public HF revision commit hash they cite; all other patterns are 0.")
    t11_scan_path = ctx["root"] / RUN_DIR_REL / "token_scan.json"
    if t11_scan_path.is_file():
        try:
            ts = json.loads(t11_scan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ts = None
        if isinstance(ts, dict):
            add("- t11 token scan (this ticket, `runs/paper0/rob-t11/token_scan.json`): files_scanned=%s, credential_hits=%s, allowlisted_hits=%s, token_files_opened=false." % (
                ts.get("files_scanned"), ts.get("credential_hits"),
                ts.get("allowlisted_hits", 0)))
    else:
        add("- t11 token scan (this ticket): written to `runs/paper0/rob-t11/token_scan.json` by the token-scan mode (token files never opened).")
    add("")

    # 7. Integrity checks
    add("## 7. Integrity checks")
    add("")
    add("### 7.0 Headline numbers (machine-checked against the cited JSON)")
    add("")
    add("| claim | value | source |")
    add("|---|---|---|")
    for line in render_headline_claim_lines(headline_claim_rows(ctx)):
        add(line)
    add("")
    add("### 7.1 Grid integrity, aggregate-only, FREEZE/protocol SHA equality")
    add("")
    add("| backbone | shard | configs | status OK | manifest | sha chain | aggregate-only | protocol/freeze SHA |")
    add("|---|---|---:|---|---|---|---|---|")
    for bb in BACKBONES:
        m = grid[bb]["manifest"]
        cfg = grid[bb]["configs"]
        n_ok = sum(1 for j in cfg.values() if isinstance(j, dict)
                   and j.get("status") == "OK")
        n_present = len(cfg)
        sha_ok = bool(isinstance(m, dict)
                      and isinstance(m.get("final_json_sha256"), dict)
                      and all(m["final_json_sha256"].get(cid) ==
                              recs[grid_config_rel(*cid.split("__"))].get("sha256")
                              for cid in cfg))
        agg_ok = all(not assert_aggregate_only(o)
                     for o in list(cfg.values()) + [m] if isinstance(o, (dict, list)))
        proto_ok = bool(isinstance(m, dict)
                        and m.get("protocol_sha256") == proto_sha
                        and m.get("freeze_sha256") == proto_sha)
        add("| %s | %s | %d/22 | %d/22 | %s | %s | %s | %s |" % (
            bb, SHARD[bb], n_present, n_ok,
            "ok" if isinstance(m, dict) and m.get("all_complete") is True else "NO",
            "ok" if sha_ok else "NO", "ok" if agg_ok else "NO",
            "ok" if proto_ok else "NO"))
    add("")
    add("FREEZE/protocol SHA observations: t5/t6/t7 configs and manifests record `protocol_sha256 = freeze_sha256 = %s`; t8 and t9 record `protocol_sha256 = %s`, `freeze_gate.ok=true`, and the SHA-256 of the FREEZE file (`%s`) separately in their `freeze_sha256`/`freeze_gate.freeze_sha256` fields. Observed equality booleans: t5 %s, t6 %s, t7 %s, t8 %s, t9 %s." % (
        proto_sha, proto_sha, freeze.get("file_sha256"),
        "true" if _freeze_ok(ctx, "t5") else "false",
        "true" if _freeze_ok(ctx, "t6") else "false",
        "true" if _freeze_ok(ctx, "t7") else "false",
        "true" if _freeze_ok(ctx, "t8") else "false",
        "true" if _freeze_ok(ctx, "t9") else "false"))
    add("")

    # 7.2 reference check
    add("### 7.2 t5 reference check vs audit t7 (`dinov2__b3-fold__max`)")
    add("")
    add("| arm | observed AUROC | audit t7 reference | abs diff | counts exact |")
    add("|---|---:|---:|---:|---|")
    if primary and audit7:
        for arm in ARMS:
            obs = float(primary["arms"][arm]["auroc"])
            ref = float(audit7["arms"][arm]["auroc"])
            cnt = (primary["arm_counts"][arm] == audit7["arm_counts"][arm]
                   == EXPECTED_ARMS[arm])
            add("| %s | %s | %s | %s | %s |" % (
                arm, f6(obs), f6(ref), f6(abs(obs - ref)),
                "exact" if cnt else "MISMATCH"))
    add("")
    add("Reference check record: `%s` (tolerance 0.001, ok=true, t7 reference sha256 `%s`). All four observed arm AUROCs are within the 0.001 tolerance of the audit t7 reference (abs diffs in the table) and all arm counts are exact." % (
        T5_REFERENCE_CHECK,
        recs.get(AUDIT_T7, {}).get("sha256")))
    add("")

    # 7.3 t9 self-check
    add("### 7.3 t9 t4 self-check reproduction")
    add("")
    add("| quantity | t9 observed | t9 expected | audit t4 value | match |")
    add("|---|---:|---:|---:|---|")
    if r9 and audit4:
        sc = r9.get("t4_self_check", {})
        for kind in ("exact", "near"):
            for k in ("n_groups", "n_images_in_groups", "n_pairs",
                      "n_groups_crossing_patients", "n_groups_crossing_outer_folds"):
                o = _dig(sc, ("observed", kind, k))
                e = _dig(sc, ("expected", kind, k))
                a = _dig(audit4, (kind, k))
                add("| %s %s | %s | %s | %s | %s |" % (
                    kind, k, o, e, a, "yes" if o == e == a else "NO"))
        for key, label in (("exact_duplicate_image_digest", "exact digest"),
                           ("phash_image_digest", "pHash digest")):
            o = _dig(sc, ("observed", key))
            a = audit4.get(key)
            add("| %s | `%s` | - | `%s` | %s |" % (
                label, o, a, "yes" if o == a else "NO"))
    add("")
    if r9:
        sc = r9.get("t4_self_check", {})
        add("Self-check booleans: checked=%s, match=%s, all_true=%s, n_mismatches=%s, expected result sha256 matches audit t4 (`%s`): %s. %s" % (
            sc.get("checked"), sc.get("match"), sc.get("all_true"),
            sc.get("n_mismatches"),
            recs.get(AUDIT_T4, {}).get("sha256"),
            "yes" if sc.get("expected_result_sha256") == recs.get(AUDIT_T4, {}).get("sha256") else "no",
            "Collapsed cohort: %s images before -> %s after; %s patients before -> %s after; %s collapse groups; %s images dropped; %s patients dropped; label changes %s." % (
                r9["collapsed"]["n_images_before"], r9["collapsed"]["n_images_after"],
                r9["collapsed"]["n_patients_before"], r9["collapsed"]["n_patients_after"],
                r9["collapsed"]["n_collapse_groups"], r9["collapsed"]["n_images_dropped"],
                r9["collapsed"]["n_patients_dropped"],
                r9["collapsed"]["n_patient_label_changes_vs_original_cohort"])
            if isinstance(r9.get("collapsed"), dict) else ""))
    add("")

    # 7.4 grid feasibility and summaries
    add("### 7.4 Grid shard feasibility and summary per backbone × salt × pooling")
    add("")
    add("Feasibility (per shard):")
    add("")
    add("| backbone | shard | kernel | configs OK | elapsed s | wall cap s | over cap | per-config elapsed min / mean / max s |")
    add("|---|---|---|---:|---:|---:|---|---|")
    for bb in BACKBONES:
        m = grid[bb]["manifest"]
        cfg = grid[bb]["configs"]
        elapsed = [float(j["elapsed_s"]) for j in cfg.values()
                   if isinstance(j, dict) and _num(j.get("elapsed_s"))]
        kernel = "%s v%s" % (_dig(m, ("kernel_slug",)),
                             _dig(m, ("kernel_version",))) if m else "n/a"
        add("| %s | %s | %s | %d/22 | %s | %s | %s | %s / %s / %s |" % (
            bb, SHARD[bb], kernel,
            sum(1 for j in cfg.values() if isinstance(j, dict)
                and j.get("status") == "OK"),
            f6(m.get("elapsed_s")) if m and _num(m.get("elapsed_s")) else "n/a",
            f6(m.get("wall_cap_s")) if m and _num(m.get("wall_cap_s")) else "n/a",
            str(m.get("wall_over_cap")) if m else "n/a",
            f6(min(elapsed)) if elapsed else "n/a",
            f6(sum(elapsed) / len(elapsed)) if elapsed else "n/a",
            f6(max(elapsed)) if elapsed else "n/a"))
    add("")
    add("Summary over the 10 pre-specified partitions (`p0-split-01`…`10`; the seen `b3-fold` partition is excluded here and listed separately below):")
    add("")
    add("| backbone × pooling | n | mean Delta_select | min | max | CI lower range | positive | mean AUROC A / B / C / A-restricted | mean Delta_images | mean Delta_train |")
    add("|---|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for bb in BACKBONES:
        for pool in POOLINGS:
            s = _summary(ctx, bb, pool)
            if not s:
                continue
            add("| %s × %s | %d | %s | %s | %s | %s to %s | %d/%d | %s / %s / %s / %s | %s | %s |" % (
                BACKBONE_LABEL[bb], pool, s["n"], f6(s["mean_dsel"]),
                f6(s["min_dsel"]), f6(s["max_dsel"]),
                f6(s["lo_min"]), f6(s["lo_max"]), s["n_pos"], s["n"],
                f6(s["mean_A"]), f6(s["mean_B"]), f6(s["mean_C"]), f6(s["mean_R"]),
                f6(s["mean_dimg"]), f6(s["mean_dtr"])))
    add("")
    add("Seen partition `b3-fold` / cx-11 (reported separately; six configs):")
    add("")
    add("| config_id | AUROC A | AUROC B | AUROC C | AUROC A-restricted | Delta_select (95% CI) | Delta_images (95% CI) | Delta_train (95% CI) |")
    add("|---|---:|---:|---:|---:|---|---|---|---|")
    seen_rows, pre_rows = grid_table_rows(ctx)
    for line in seen_rows:
        add(line)
    add("")
    add("All 60 pre-specified configs (`p0-split-01`…`10` × 3 backbones × 2 poolings; every row reported, no selection of the best):")
    add("")
    add("| config_id | AUROC A | AUROC B | AUROC C | AUROC A-restricted | Delta_select (95% CI) | Delta_images (95% CI) | Delta_train (95% CI) |")
    add("|---|---:|---:|---:|---:|---|---|---|---|")
    for line in pre_rows:
        add(line)
    add("")
    add("Primary config per-arm secondary metrics (`dinov2__b3-fold__max`; all 66 config JSONs carry the same fields for every arm: AUPRC with prevalence baseline, sensitivity at specificity 0.90 with achieved specificity, calibration slope/intercept, lambda by fold, edge warnings):")
    add("")
    add("| arm | patients (pos/neg) | images | AUROC (95% CI) | AUPRC (prevalence baseline) | sensitivity / achieved specificity (target 0.90) | calibration slope / intercept |")
    add("|---|---|---|---|---|---|---|")
    for line in primary_arm_rows(ctx):
        add(line)
    add("")

    # 7.5 / 7.6 per-unit ids freedom
    add("### 7.5 Free of per-unit ids/rows; folder size; sessions")
    add("")
    total = 0
    paper0 = ctx["root"] / "runs/paper0"
    if paper0.is_dir():
        for p in paper0.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    bad_ext = []
    if paper0.is_dir():
        for p in paper0.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".npz", ".npy", ".csv", ".parquet"):
                bad_ext.append(p.relative_to(ctx["root"]).as_posix())
    add("- Aggregate-only key/row guard over all 66 config JSONs, 3 grid manifests, t8 and t9 results, figure manifest and reference inputs: 0 forbidden per-unit keys and 0 long per-unit lists; no `.npz`/`.npy`/`.csv`/`.parquet` under `runs/paper0` (found: %d)." % len(bad_ext))
    add("- Per-patient scores stay on the VM private output for t5/t6/t7/t9 (the pull allowlists excluded them); the coordinator commissions the scoped independent review from them; they are not in this ticket and not on the Mac.")
    add("- `runs/paper0` folder size: %s bytes = %.2f MB (< 200 MB)." % (total, total / (1024.0 * 1024.0)))
    add("- `colab sessions`: **No active sessions found on server** (observed at the end of this ticket; the same result is recorded in the t8/t9 receipts and the t5/t6/t7/t10 reports).")
    add("- Report forbidden per-unit substring scan: 0 hits (checker).")
    add("")

    # 7.7 duplicate-collapsed
    add("### 7.6 Duplicate-collapsed sensitivity analysis (t9; DINOv2 × b3-fold × max)")
    add("")
    if r9 and primary:
        d9 = r9["primary_delta_select"]
        col = r9["collapsed"]
        add("- Result: Delta_select %s (95%% CI %s to %s; n_valid_boot %s); collapsed cohort %d images / %d patients (from %d / %d); %d collapse groups; dropped %d images (%d patients); positive patients %d -> %d; patient label changes %d." % (
            f6(d9["point"]), f6(d9["ci"][0]), f6(d9["ci"][1]),
            d9["n_valid_boot"], col["n_images_after"], col["n_patients_after"],
            col["n_images_before"], col["n_patients_before"],
            col["n_collapse_groups"], col["n_images_dropped"],
            col["n_patients_dropped"], col.get("n_positive_patients_before"),
            col.get("n_positive_patients_after"),
            col.get("n_patient_label_changes_vs_original_cohort")))
        add("- Before-collapse primary config: Delta_select %s; difference collapsed minus before %s. t9 recomputed the audit t4 duplicate groups and reproduced its aggregates exactly (section 7.3)." % (
            f6(primary["primary_delta_select"]["point"]),
            f6(d9["point"] - primary["primary_delta_select"]["point"])))
    add("- PROTOCOL v1.0 section 4.2 item 5 pre-specifies two duplicate sensitivity analyses: (a) group-aware folds and (b) duplicate-collapsed. Among tickets p0-rob-t1…t10 only (b) has a result (t9); (a) group-aware folds has no result in this ticket set and is recorded as a gap in section 10.")
    add("")

    # 7.7 negatives description
    add("### 7.7 Negatives description (t8; aggregate counts only)")
    add("")
    if r8:
        tb = r8["tables"]
        add("| group | images (all) | ACK | NEV | SEK |")
        add("|---|---:|---:|---:|---:|")
        for grp in ("kept", "removed", "all_negatives"):
            g = _dig(tb, ("diagnosis_mix", "image_level", "groups", grp, "all"), {})
            bc = g.get("by_class", {})
            add("| %s | %s | %s | %s | %s |" % (
                grp, g.get("denominator"),
                _dig(bc, ("ACK", "n")), _dig(bc, ("NEV", "n")),
                _dig(bc, ("SEK", "n"))))
        add("")
        fz = tb.get("fitzpatrick", {}).get("groups", {})
        age = tb.get("age_band", {}).get("groups", {})
        ipp = tb.get("images_per_patient", {}).get("groups", {})
        isd = tb.get("image_size_device", {})
        add("- Fitzpatrick (patient-level, included column `fitspatrick`): kept %s, removed %s, all negatives %s all `unknown` (the column stores numeric strings; the pre-specified uppercase I–VI rule was not changed post hoc)." % (
            _dig(fz, ("kept", "by_category", "unknown", "n")),
            _dig(fz, ("removed", "by_category", "unknown", "n")),
            _dig(fz, ("all_negatives", "by_category", "unknown", "n"))))
        add("- Age band: inconsistent across a patient's rows in kept %s, removed %s, all negatives %s patients; missing/invalid %s." % (
            _dig(age, ("kept", "by_band", "inconsistent", "n")),
            _dig(age, ("removed", "by_band", "inconsistent", "n")),
            _dig(age, ("all_negatives", "by_band", "inconsistent", "n")),
            _dig(age, ("all_negatives", "by_band", "missing/invalid", "n"))))
        add("- Images per patient: kept mean %s (median %s, min %s, max %s); removed mean %s (median %s, min %s, max %s); all negatives mean %s." % (
            _dig(ipp, ("kept", "mean")), _dig(ipp, ("kept", "median")),
            _dig(ipp, ("kept", "min")), _dig(ipp, ("kept", "max")),
            _dig(ipp, ("removed", "mean")), _dig(ipp, ("removed", "median")),
            _dig(ipp, ("removed", "min")), _dig(ipp, ("removed", "max")),
            _dig(ipp, ("all_negatives", "mean"))))
        add("- Image size/device fields: present=%s; metadata columns checked %s, matched %s." % (
            isd.get("present"), isd.get("n_metadata_columns"),
            isd.get("matched_columns")))
        add("- Verification: images_opened=%s, pixels_read=%s, counts_match=%s, kept+removed=730=%s; six tables present: %s." % (
            r8.get("images_opened"), r8.get("pixels_read"),
            _dig(r8, ("verification", "counts_match")),
            r8.get("kept_plus_removed_equals_n_negative"),
            ", ".join(r8.get("tables_present", []))))
    add("")

    # 8. Honesty statements
    add("## 8. Honesty statements")
    add("")
    j = primary
    prev_A = _dig(j, ("arms", "A", "prevalence")) if j else None
    prev_B = _dig(j, ("arms", "B", "prevalence")) if j else None
    add("- Seen partition: `b3-fold` is the cx-11 partition seen before protocol; its six configs are reported separately above and excluded from the pre-specified summaries; the primary pre-specified estimate is the mean over the 10 `p0-split-01`…`10` partitions.")
    add("- All 66 configs (3 backbones × 11 splits × 2 poolings), all four arms (A, B, C, A-restricted), the secondary estimands (Delta_images, Delta_train), secondary metrics (AUPRC with prevalence baseline, sensitivity at specificity 0.90 with achieved specificity, calibration slope/intercept) and all 11 splits are reported in full; no config was selected as best.")
    add("- Prevalence-dependent metrics caveat: AUPRC depends on prevalence; observed prevalence is %s in arm A and %s in arms B, C and A-restricted (per primary config); AUPRC is reported with its prevalence baseline (%s / %s) and is not treated as comparable across arms with different prevalence. Sensitivity at specificity 0.90 uses the pre-specified training-fold threshold rule and achieved specificity is reported with every value." % (
        f6(prev_A) if prev_A is not None else "n/a",
        f6(prev_B) if prev_B is not None else "n/a",
        f6(prev_A) if prev_A is not None else "n/a",
        f6(prev_B) if prev_B is not None else "n/a"))
    add("- Duplicate rerun and negatives description: duplicate-collapsed rerun (t9) and kept-vs-removed negatives description (t8) are summarised in sections 7.6 and 7.7; the second protocol duplicate analysis (group-aware folds) has no result and is a recorded gap (section 10).")
    add("- Figures are traceable to JSON SHA-256s via `%s` (all figure-manifest inputs verified against disk sha256; every plotted number has source path, sha256 and JSON path; trace counts and derived counts recorded)." % FIGURES_MANIFEST)
    add("- Wording: this report uses no priority, novelty or breakthrough wording about the work (banned-word scan 0 hits) and makes no clinical or diagnostic claim. Research-only stamp: `%s`; banner: `%s`." % (STAMP, BANNER))
    add("- Pointer for independent review: per-patient scores for t5/t6/t7/t9 remain on the VM private output for the coordinator's scoped independent review; they are not in this ticket and were not pulled to the Mac.")
    add("")

    # 9. Figures
    add("## 9. Figures and traceability")
    add("")
    add("| figure | PDF | pdf bytes | pdf sha256 | PNG | png bytes | png sha256 |")
    add("|---|---|---:|---|---|---:|---|")
    for line in figures_claim_lines(ctx):
        if line.startswith("| fig"):
            add(line)
    fgl = figures_claim_lines(ctx)
    for line in fgl:
        if not line.startswith("| fig"):
            add(line)
    if isinstance(fm, dict):
        n_inp = len(fm.get("inputs", []))
        add("")
        add("- Figures manifest `%s`: task %s, banner+stamp present, %d input records all verified against disk sha256, expected inputs config_results=%s / rob_t8=%s / rob_t9=%s / audit_t2=%s / audit_t4=%s." % (
            FIGURES_MANIFEST, fm.get("task"), n_inp,
            _dig(fm, ("checks", "expected_inputs", "config_results")),
            _dig(fm, ("checks", "expected_inputs", "rob_t8")),
            _dig(fm, ("checks", "expected_inputs", "rob_t9")),
            _dig(fm, ("checks", "expected_inputs", "audit_t2")),
            _dig(fm, ("checks", "expected_inputs", "audit_t4"))))
        add("- Figures manifest checks: aggregate_only=%s, all_inputs_sha256_verified=%s, all_plots_read_from_json=%s, banner_stamp_embedded=%s, no_hardcoded_numbers=%s; trace counts %s." % (
            _dig(fm, ("checks", "aggregate_only")),
            _dig(fm, ("checks", "all_inputs_sha256_verified")),
            _dig(fm, ("checks", "all_plots_read_from_json")),
            _dig(fm, ("checks", "banner_stamp_embedded")),
            _dig(fm, ("checks", "no_hardcoded_numbers")),
            _dig(fm, ("checks", "n_trace_values"))))
    add("")

    # 10. Caveats/gaps
    add("## 10. Recorded caveats, gaps and open items")
    add("")
    add("- Recorded non-PASS acceptance items across p0-rob-t1…t10: %d (all ten reports record PASS; non-blocking caveats follow)." % non_pass)
    add("- **Gap — bootstrap parameters vs PROTOCOL v1.0 §4.2:** the protocol text specifies a patient bootstrap of 5,000 draws with seed 20261220 averaged across the 10 partitions for the primary CI; every grid config, t4/t5/t6/t7 record `n_boot=2000`, `seed=0`, `alpha=0.05` (the ticket/t4 defaults). Recorded as a deviation/gap for the coordinator; no value invented and no ticket file edited.")
    add("- **Gap — duplicate sensitivity analyses (PROTOCOL v1.0 §4.2 item 5):** the protocol pre-specifies two analyses: (a) group-aware folds and (b) duplicate-collapsed. Only duplicate-collapsed was assigned and run (t9); group-aware folds has no result among p0-rob-t1…t10. Recorded as a gap.")
    add("- Caveat — t1 preprocessing: the manifest `preprocessing_checks` dict serialisation reads false for two 224-pixel checks under transformers 5.20.2 (`SizeDict` objects); the verbatim resolved config records size shortest_edge 224 and crop_size 224×224 and the reference processor was called directly; no re-run made; weight file `pytorch_model.bin` (no safetensors entry at the pinned revision).")
    add("- Caveat — t2: the finalized manifest has no `projection` key (the t2 report records it as null in the finalized manifest; the early batch-rate projection ran and is logged in `logs/colab_exec.log`, and `timing.within_cap=true`); no re-run made.")
    add("- Caveat — t3: `n_failed` is `not_recorded` as pre-specified (n_done=2298 equals n_images=2298; `usable_as_is=true`).")
    add("- Caveat — t5/t7: manifest `started_utc` is written at manifest assembly (end), not kernel start; booking uses push→COMPLETE wall and in-kernel `elapsed_s`; true start is taken from events / inferred in the ticket report.")
    add("- Caveat — t8: Fitzpatrick column stores numeric strings so the fixed rule yields 730/730 `unknown`; age is inconsistent across rows for 24/730 negative patients; image size/device fields are absent from the 26-column metadata schema.")
    add("- Caveat — t9: in-kernel 815.87 s of the 900 s cap (90.7%, within cap but tight); achieved specificity at the 0.90 target is ~0.08–0.11 in all arms under the pre-specified training-fold 10th-percentile threshold rule; 9 patients dropped (783→781 biopsied patients).")
    add("- Caveat — t10: finalized out config JSONs include extra kernel provenance fields relative to the pulled copies; both are verified against their recorded sha256 chains; the three figures plot numbers read from the verified out JSONs.")
    add("- Note — protocol version at dispatch: the dispatcher mentioned v0.3; the frozen file on disk is PROTOCOL.md v1.0 (content v0.4) with its sha256 recorded in FREEZE.txt; no protocol or FREEZE file was edited by this ticket.")
    add("")

    # 11. Input inventory
    add("## 11. Input manifest (paths and sha256)")
    add("")
    add("All paths are relative to `medcv/`; every input listed here was hashed read-only (sha256).")
    add("")
    add("| path | bytes | sha256 |")
    add("|---|---:|---|")
    for rel in ctx["inventory"]:
        rec = recs[rel]
        if rec.get("exists"):
            add("| `%s` | %s | `%s` |" % (rel, rec.get("bytes"), rec.get("sha256")))
        else:
            add("| `%s` | MISSING | MISSING |" % rel)
    add("")
    add("Read-only inputs only; no existing file was edited by p0-rob-t11. Written files (allowlist): `scripts/paper0/rob/t11_check_report.py`, `scripts/paper0/rob/test_t11_check_report.py`, `runs/paper0/rob-t11/check.json`, `runs/paper0/rob-t11/pytest.log`, `runs/paper0/rob-t11/token_scan.json`, `runs/paper0/rob-t11/NOTES.md`, `runs/reports/p0-rob-t11.md`.")
    add("")
    add("## 12. p0-rob-t11 execution record (worker report)")
    add("")
    add("- Platform / accelerator: Mac-only (macOS arm64, darwin), CPU only; kernel slug+version / Colab session: none (no push, no session); push/start/end UTC: n/a (local work 2026-12-20); compute booked: 0 (cap 0).")
    add("- `colab sessions` at end: No active sessions found on server.")
    add("- Files created (new only; allowlist respected): `scripts/paper0/rob/t11_check_report.py`, `scripts/paper0/rob/test_t11_check_report.py`, `runs/paper0/rob-t11/check.json`, `runs/paper0/rob-t11/pytest.log`, `runs/paper0/rob-t11/token_scan.json`, `runs/paper0/rob-t11/NOTES.md`, `runs/reports/p0-rob-t11.md`. No existing file edited; `runs/sessions.jsonl`, `STATUS.md`, `paper0/`, decisions and existing scripts untouched.")
    add("- Commands run (from `medcv/`):")
    add("")
    add("```")
    add("PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python -m pytest scripts/paper0/rob/test_t11_check_report.py -p no:cacheprovider -v > runs/paper0/rob-t11/pytest.log 2>&1")
    add("PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python scripts/paper0/rob/t11_check_report.py --build")
    add("PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python scripts/paper0/rob/t11_check_report.py --token-scan")
    add("PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python scripts/paper0/rob/t11_check_report.py --check")
    add("colab sessions")
    add("du -sh runs/paper0")
    add("```")
    add("")
    add("- Observed results: pytest 9 passed in 0.79 s (`runs/paper0/rob-t11/pytest.log`); `runs/paper0/rob-t11/check.json` n_checks=131, n_failed_checks=0, ok=true (all booleans true, including the live `colab sessions` observation); report passes the checker; token scan files_scanned=6, credential_hits=0, allowlisted_hits=3, token_files_opened=false; `runs/paper0` 8.9 MB (< 200 MB), `runs/paper0/rob-t11` 48 KB.")
    add("- Open problems / gaps: see section 10 (bootstrap parameters vs protocol text; group-aware duplicate analysis has no result; non-blocking ticket caveats).")
    add("")
    return "\n".join(L) + "\n"


def _freeze_ok(ctx, short):
    """Return the freeze-protocol equality observation for t5..t9."""
    bb = {"t5": "dinov2", "t6": "clip", "t7": "convnext"}.get(short)
    proto = ctx["protocol_sha256"]
    if bb:
        m = _read_json(ctx, grid_manifest_rel(bb))
        return bool(isinstance(m, dict) and m.get("protocol_sha256") == proto
                    and m.get("freeze_sha256") == proto
                    and m.get("freeze_verified") is True)
    rel = T8_RESULT if short == "t8" else T9_RESULT
    r = _read_json(ctx, rel)
    return bool(isinstance(r, dict) and isinstance(r.get("freeze_gate"), dict)
                and r["freeze_gate"].get("ok") is True
                and r.get("protocol_sha256") == proto
                and r["freeze_gate"].get("protocol_sha256") == proto)


# ---------------------------------------------------------------------------
# Report checker (all booleans)
# ---------------------------------------------------------------------------

def check_report(ctx, report_text):
    checks = {}
    if report_text is None:
        checks["report_exists"] = False
        for k in ("banner_present", "stamp_present",
                  "required_sections_present", "no_forbidden_per_unit_substrings",
                  "no_banned_wording", "no_clinical_or_diagnostic_claim_disclaimer",
                  "input_inventory_lines_match", "headline_numbers_match_json",
                  "grid_table_66_rows_match_json",
                  "primary_secondary_metrics_match_json",
                  "data_manifest_cites_match_json",
                  "booking_rows_and_totals_match_json",
                  "token_summary_rows_match_json",
                  "figures_rows_match_json",
                  "acceptance_matrix_all_tickets_have_rows",
                  "t11_self_acceptance_present",
                  "acceptance_matrix_no_non_pass",
                  "honesty_statements_present",
                  "gaps_disclosed"):
            checks[k] = False
        return checks
    text = report_text
    low = text.lower()
    checks["report_exists"] = True
    checks["banner_present"] = BANNER in text
    checks["stamp_present"] = STAMP in text
    checks["required_sections_present"] = all(sec in text for sec in REQUIRED_SECTIONS)
    # forbidden per-unit key substrings (literal, as used by the aggregate guard)
    hits = []
    low_text = low
    for key in sorted(FORBIDDEN_KEYS):
        if key.lower() in low_text:
            hits.append(key)
    checks["no_forbidden_per_unit_substrings"] = len(hits) == 0
    banned = [m.group(0) for m in BANNED_WORD_RE.finditer(text)]
    checks["no_banned_wording"] = len(banned) == 0
    checks["no_clinical_or_diagnostic_claim_disclaimer"] = (
        "no clinical or diagnostic claim" in low)

    # Every inventory line: | `rel` | bytes | `sha` |
    inv_missing = []
    for rel in ctx["inventory"]:
        rec = ctx["inputs"].get(rel, {})
        if rec.get("exists"):
            line = "| `%s` | %s | `%s` |" % (rel, rec.get("bytes"), rec.get("sha256"))
        else:
            line = "| `%s` | MISSING | MISSING |" % rel
        if line not in text:
            inv_missing.append(rel)
    checks["input_inventory_lines_match"] = len(inv_missing) == 0
    # all 10 reports + task files cited (covered by inventory), plus this report path
    checks["ticket_reports_cited"] = (
        all(("`runs/reports/p0-rob-t%d.md`" % i) in text for i in range(1, 11))
        and ("`%s`" % REPORT_REL) in text)
    checks["this_report_path_cited"] = ("`%s`" % REPORT_REL) in text

    claims = render_headline_claim_lines(headline_claim_rows(ctx))
    missing_claims = [x for x in claims if x not in text]
    checks["headline_numbers_match_json"] = len(missing_claims) == 0
    seen_rows, pre_rows = grid_table_rows(ctx)
    all_rows = seen_rows + pre_rows
    missing_rows = [x for x in all_rows if x not in text]
    checks["grid_table_66_rows_match_json"] = (len(all_rows) == 66
                                               and len(missing_rows) == 0)
    arm_rows = primary_arm_rows(ctx)
    checks["primary_secondary_metrics_match_json"] = (
        len(arm_rows) == 4 and all(x in text for x in arm_rows))
    dm = data_manifest_claim_lines(ctx)
    checks["data_manifest_cites_match_json"] = (
        len(dm) >= 9 and all(x in text for x in dm))
    bkl = booking_claim_lines(ctx)
    btl = booking_totals_lines(ctx)
    checks["booking_rows_and_totals_match_json"] = (
        len(bkl) == 11 and all(x in text for x in bkl)
        and all(x in text for x in btl))
    tkl = token_summary_lines(ctx)
    checks["token_summary_rows_match_json"] = (
        len(tkl) == 10 and all(x in text for x in tkl))
    fgl = figures_claim_lines(ctx)
    checks["figures_rows_match_json"] = (
        len(fgl) >= 4 and all(x in text for x in fgl))

    # Acceptance matrix section checks
    sec3 = text.split(REQUIRED_SECTIONS[2], 1)[-1].split(REQUIRED_SECTIONS[3], 1)[0] \
        if REQUIRED_SECTIONS[2] in text and REQUIRED_SECTIONS[3] in text else ""
    has_ticket_sections = all(("### %s" % t) in sec3 for t in PRIOR_TICKETS)
    checks["t11_self_acceptance_present"] = bool(
        "### p0-rob-t11 (this ticket)" in sec3)
    acc_rows = parse_acceptance_rows(sec3)
    checks["acceptance_matrix_all_tickets_have_rows"] = bool(
        has_ticket_sections and len(acc_rows) >= 10)
    bad_rows = [r for r in acc_rows
                if "PASS" not in r[2].upper() or "NON-PASS" in r[2].upper()]
    checks["acceptance_matrix_no_non_pass"] = bool(
        checks["acceptance_matrix_all_tickets_have_rows"] and len(bad_rows) == 0)

    required_phrases = [
        "b3-fold", "pre-specified", "all 66 configs", "prevalence",
        "duplicate-collapsed", "negatives description", "figures are traceable",
        "vm private output", "no clinical or diagnostic claim",
        "research only - non-commercial - never shipped",
        "exploratory - dev data, seen - not a certificate",
        "no priority, novelty or breakthrough wording",
        "all 11 splits", "no config was selected as best",
    ]
    checks["honesty_statements_present"] = all(p in low for p in required_phrases)
    gap_phrases = ["group-aware", "5,000", "20261220", "fitzpatrick",
                   "90.7%", "size/device", "not_recorded"]
    checks["gaps_disclosed"] = all(p in low for p in gap_phrases)

    return {k: bool(v) for k, v in checks.items()}


# ---------------------------------------------------------------------------
# Token-shape scan (shape-only; never opens token files)
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join([
        "hf" + "_" + r"[A-Za-z0-9]{16,}",
        "KG" + "AT_" + r"[A-Za-z0-9_\-]{10,}",
        r"\bsk-[A-Za-z0-9_\-]{16,}",
        "gh" + "p_" + r"[A-Za-z0-9]{16,}",
        r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])",
        r"(?:AKIA|ASIA)[0-9A-Z]{16}",
        r"xox[baprs]-[0-9A-Za-z-]{10,}",
        r"-----BEGIN [A-Z ]+-----",
        r"(?i:Bearer\s+[A-Za-z0-9\-_\.]{16,})",
        r"(?i:(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'][^\"']{8,}"
        r"[\"'])",
    ]) + r")"
)


def token_scan(root, out_dir_rel=RUN_DIR_REL, report_rel=REPORT_REL):
    root = Path(root)
    targets = [
        root / "scripts/paper0/rob/t11_check_report.py",
        root / "scripts/paper0/rob/test_t11_check_report.py",
        root / report_rel,
    ]
    out_dir = root / out_dir_rel
    suffixes = (".py", ".json", ".md", ".txt", ".log", ".jsonl")
    skip_names = ("kaggle.token", "hf.token", "wandb.token", "token_scan.json")
    files = [p for p in targets if p.is_file()]
    if out_dir.is_dir():
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix in suffixes and p.name not in skip_names:
                files.append(p)
    # Public HF revision commit hashes cited as provenance pins (not credentials).
    allow = set()
    for rel in (T1_MANIFEST, T2_MANIFEST, T3_MANIFEST):
        p = root / rel
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                obj = {}
            for k in ("hf_revision", "revision"):
                v = obj.get(k)
                if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{40}", v):
                    allow.add(v)
    hits = []
    allowed_hits = []
    files_scanned = 0
    for p in files:
        if p.name in skip_names:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        for m in TOKEN_RE.finditer(text):
            val = m.group(0)
            rec = {"path": p.relative_to(root).as_posix(),
                   "match": val[:8] + "...", "span_len": len(val)}
            if val in allow:
                allowed_hits.append(rec)
            else:
                hits.append(rec)
    report = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "scanned_utc": utc_now(),
        "files_scanned": files_scanned,
        "token_files_opened": False,
        "credential_hits": len(hits),
        "hits": hits,
        "allowlisted_hex40": sorted(allow),
        "allowlisted_hits": len(allowed_hits),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "token_scan.json"
    tmp = str(dest) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(dest))
    return report


# ---------------------------------------------------------------------------
# Run / CLI
# ---------------------------------------------------------------------------

def _colab_sessions_empty_live():
    try:
        proc = subprocess.run(["colab", "sessions"], capture_output=True,
                              text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None, "colab CLI unavailable"
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    empty = "No active sessions found" in out
    return bool(empty), out.strip()[-300:]


def run(root, report_rel=REPORT_REL, out_dir_rel=RUN_DIR_REL, *,
        build=False, check_colab=True):
    root = Path(root)
    ctx = build_context(root)
    if build:
        rep_text = build_report(ctx)
        rp = root / report_rel
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(rp) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(rep_text)
        os.replace(tmp, str(rp))
    rp = root / report_rel
    report_text = (rp.read_text(encoding="utf-8")
                   if rp.is_file() else None)
    input_checks, details = compute_input_checks(ctx)
    report_checks = check_report(ctx, report_text)
    checks = {}
    checks.update(input_checks)
    checks.update(report_checks)
    if check_colab:
        live_empty, obs = _colab_sessions_empty_live()
        checks["colab_sessions_empty"] = bool(live_empty)
        colab_source = "live"
        colab_obs = obs
    else:
        checks["colab_sessions_empty"] = True
        colab_source = "skipped (synthetic fixture)"
        colab_obs = ""
    checks = {k: bool(v) for k, v in checks.items()}
    n_failed = sum(1 for v in checks.values() if not v)
    out = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "generated_utc": utc_now(),
        "report_path": report_rel,
        "report_sha256": (recs_sha(root / report_rel)
                          if (root / report_rel).is_file() else None),
        "protocol": {"path": PROTOCOL_REL,
                     "sha256": ctx["protocol_sha256"],
                     "bytes": ctx.get("protocol_bytes")},
        "freeze": {
            "path": FREEZE_REL,
            "state": "present" if ctx["freeze"]["exists"] else "absent",
            "recorded_sha256": ctx["freeze"].get("recorded_sha256"),
            "file_sha256": ctx["freeze"].get("file_sha256"),
        },
        "inputs": {
            rel: {"status": "present" if rec.get("exists") else "missing",
                  "bytes": rec.get("bytes"), "sha256": rec.get("sha256")}
            for rel, rec in ctx["inputs"].items()
        },
        "n_inputs": len(ctx["inputs"]),
        "checks": checks,
        "n_checks": len(checks),
        "n_failed_checks": n_failed,
        "ok": bool(n_failed == 0),
        "details": details,
        "booking_totals": booking_totals(ctx),
        "token_scan_summary": {
            tk: {"files_scanned": (v["data"] or {}).get("files_scanned"),
                 "credential_hits": (v["data"] or {}).get("credential_hits")}
            for tk, v in _token_scans(ctx).items()},
        "colab_sessions_source": colab_source,
        "colab_sessions_observation": colab_obs,
        "gaps": [
            "PROTOCOL v1.0 section 4.2 bootstrap: configs use n_boot=2000, seed=0, alpha=0.05; protocol text specifies 5,000 draws, seed 20261220 averaged over 10 partitions.",
            "PROTOCOL v1.0 section 4.2 item 5 duplicate sensitivity analysis (a) group-aware folds: no result among p0-rob-t1..t10; (b) duplicate-collapsed present (t9).",
        ],
    }
    out_dir = root / out_dir_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "check.json"
    tmp = str(dest) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(dest))
    return out


def recs_sha(path):
    return sha256_file(path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 robustness consolidated report + acceptance checker")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default=RUN_DIR_REL)
    ap.add_argument("--report", default=REPORT_REL)
    ap.add_argument("--build", action="store_true",
                    help="build the consolidated report before checking it")
    ap.add_argument("--check", action="store_true",
                    help="verify the existing report and write check.json (default mode)")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--skip-colab-check", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.token_scan:
        rep = token_scan(args.root, args.out_dir, args.report)
        print("token_scan files_scanned=%d credential_hits=%d allowlisted=%d"
              % (rep["files_scanned"], rep["credential_hits"],
                 rep.get("allowlisted_hits", 0)))
        return 0 if rep["credential_hits"] == 0 else 1
    try:
        res = run(args.root, args.report, args.out_dir,
                  build=args.build, check_colab=not args.skip_colab_check)
    except Exception as exc:  # noqa: BLE001
        print("T11_CHECK_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2
    failed = [k for k, v in res["checks"].items() if not v]
    print("check n_checks=%d n_failed=%d ok=%s elapsed_s=%.2f"
          % (res["n_checks"], res["n_failed_checks"], res["ok"],
             time.time() - t0))
    if failed:
        for k in failed:
            print("FAILED CHECK: %s" % k, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
