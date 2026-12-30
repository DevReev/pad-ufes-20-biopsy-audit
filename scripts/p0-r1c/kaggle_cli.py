#!/usr/bin/env python3
"""Run the Kaggle CLI with the owner token injected as KAGGLE_API_TOKEN.

The token file (../kaggle.token) is read inside this process only and passed to
the child as an environment variable; it is never printed, logged or put on a
command line.  Output is returned as text.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TOKEN_FILE = os.path.join(ROOT, "kaggle.token")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: kaggle_cli.py <kaggle args>")
        return 2
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN"):
        with open(TOKEN_FILE, "rb") as f:
            env["KAGGLE_API_TOKEN"] = f.read().strip().decode("utf-8", "replace")
    p = subprocess.run(["kaggle"] + argv, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(p.stdout)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
