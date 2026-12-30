#!/usr/bin/env python3
"""Shape-only token scan for p0-fix6c touched files (no secret file is opened)."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

MEDCV = Path(__file__).resolve().parents[3]
OUT = MEDCV / "runs" / "paper0" / "p0-fix6c"
PATTERNS = [
    ("hf_prefix", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("kgat_prefix", re.compile(r"\bKGAT_[A-Za-z0-9]{8,}")),
    ("sk_prefix", re.compile(r"\bsk-[A-Za-z0-9]{16,}")),
    ("ghp_prefix", re.compile(r"\bghp_[A-Za-z0-9]{16,}")),
    ("hex40", re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40}(?![0-9a-fA-F])")),
    ("long_opaque", re.compile(r"(?<![A-Za-z0-9_./:@+-])[A-Za-z0-9_+/=]{48,}")),
]
TEXT_EXT = {".py", ".md", ".json", ".txt", ".log"}


MODEL_REVISIONS = set()


def _load_model_revisions():
    man = ["runs/paper0/fix1-t1/out/p0f1_manifest.json",
           "runs/paper0/rob-t1/out/p0r1_manifest.json",
           "runs/paper0/rob-t2/out/p0r2_manifest.json",
           "runs/paper0/rob-t3/out/p0r3_manifest.json"]
    for rel in man:
        d = json.loads((MEDCV / rel).read_text(encoding="utf-8"))
        for k in ("hf_revision", "revision"):
            if isinstance(d.get(k), str):
                MODEL_REVISIONS.add(d[k])


def scan_text(rel: str, text: str):
    hits = []
    for name, pat in PATTERNS:
        for m in pat.finditer(text):
            tok = m.group(0)
            if name == "long_opaque" and re.fullmatch(r"[0-9a-fA-F]{64}", tok):
                continue  # sha256 provenance digest
            if name == "hex40" and tok in MODEL_REVISIONS:
                hits.append({"file": rel, "pattern": name,
                             "token_prefix": tok[:8], "length": len(tok),
                             "classification": "expected: public model revision"})
                continue
            hits.append({"file": rel, "pattern": name, "token_prefix": tok[:8],
                         "length": len(tok), "classification": "unexpected"})
    return hits


def main():
    files = []
    for base in (MEDCV / "scripts" / "paper0" / "p0-fix6c", OUT):
        for p in sorted(base.rglob("*")):
            if p.is_file():
                files.append(p)
    rpt = MEDCV / "runs" / "reports" / "p0-fix6c.md"
    if rpt.is_file():
        files.append(rpt)
                # do not scan the figures binaries as text; scan manifests only
    files = [p for p in files if p.suffix in TEXT_EXT or p.name == "figures_manifest.json"]
    # remove caches
    files = [p for p in files if "__pycache__" not in p.parts]
    _load_model_revisions()
    hits = []
    for p in files:
        rel = str(p.relative_to(MEDCV))
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits.extend(scan_text(rel, text))
    out = {
        "task": "p0-fix6c",
        "scanned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files_scanned": len(files),
        "token_files_opened": False,
        "credential_hits": sum(1 for h in hits if
                               h.get("classification") == "unexpected"),
        "hits": hits,
        "note": ("sha256 provenance digests (64 hex characters) are expected in "
                 "supplement_sources.json and figures_manifest.json and are not "
                 "flagged."),
    }
    path = OUT / "token_scan.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("scanned", len(files), "files; hits", len(hits),
          "credential hits", out["credential_hits"])
    for h in hits[:20]:
        print(" ", h)


if __name__ == "__main__":
    main()
