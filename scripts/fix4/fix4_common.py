#!/usr/bin/env python3
"""Shared helpers for Paper 0 fix4 (Mac only, aggregate JSON only).

Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED
Publication wording for seen items: "seen before protocol freeze"
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-fix4"
SEEN_BEFORE = "seen before protocol freeze"
PROTOCOL_SHA256 = (
    "8cbe80aed184fbd8f96a51e520796d45076b5bcbf647dad98075d008c9a9f7aa"
)

HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2]
T10_PATH = HERE.parent / "rob" / "t10_figures.py"


def load_t10():
    spec = importlib.util.spec_from_file_location("t10_figures", T10_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def display_path(path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(MEDCV_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        try:
            return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except (ValueError, OSError):
            return str(p)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))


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

SKIP_NAMES = ("kaggle.token", "hf.token", "wandb.token", "token_scan.json")
SCAN_SUFFIXES = (".py", ".md", ".json", ".txt", ".log", ".jsonl")


def token_scan(paths, out_dir):
    """Shape-only token-pattern scan; never opens token files."""
    out_dir = Path(out_dir)
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file() and q.suffix in SCAN_SUFFIXES:
                    files.append(q)
    seen = set()
    hits = []
    files_scanned = 0
    for p in files:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        if p.name in SKIP_NAMES:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        for m in TOKEN_RE.finditer(text):
            hits.append({
                "path": display_path(p),
                "match": m.group(0)[:8] + "...",
                "span_len": len(m.group(0)),
            })
    report = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "scanned_utc": utc_now(),
        "files_scanned": files_scanned,
        "token_files_opened": False,
        "credential_hits": len(hits),
        "hits": hits,
    }
    write_json_atomic(out_dir / "token_scan.json", report)
    return report
