#!/usr/bin/env python3
"""Shape-only token scan over the p0-r1a files touched (never opens token files)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1a_common as rc

ALLOW = (
    "dd6d01a7522ef837273d5c8db2fa66c080b36aa7c66203e4f5891b18b1291b1b"[:40],
    "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "57c216476eefef5ab752ec549e440a49ae4ae5f3",
    "67758fcbcf9f007ec7630bf8636b74a8f24e52a0",
)
paths = [
    "scripts/paper0/p0-r1a",
    "runs/paper0/p0-r1a",
    "runs/reports/p0-r1a.md",
]
res = rc.scan_tokens(paths, allow_hex40=ALLOW)
out = "runs/paper0/p0-r1a/token_scan.json"
with open(out, "w") as fh:
    json.dump(res, fh, indent=2, sort_keys=True)
print(json.dumps({"ok": res["ok"], "n_files": res["n_files"], "n_bytes": res["n_bytes"],
                  "hits": len(res["hits"])}))
