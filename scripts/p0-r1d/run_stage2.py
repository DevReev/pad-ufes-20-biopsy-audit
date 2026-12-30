#!/usr/bin/env python3
"""run_stage2.py -- p0-r1d stage 2 build from the real p0-r1b / p0-r1a files.

Writes to runs/paper0/p0-r1d/out/ (Tables 4, 5, 6, Figure 4 + caption,
supplement v9). No synthetic stamp is added.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402
import build_tables  # noqa: E402
import build_fig4  # noqa: E402
import build_supplement_v9  # noqa: E402


def main():
    results = U.REAL_RESULTS
    cohort = U.COHORT_COUNTS
    out = U.OUT2_DIR
    src = U.S(results)
    assert src.sha256 == U.REAL_RESULTS_SHA256, src.sha256
    build_tables.build(results, out, cohort)
    build_fig4.build(results, U.F6A_PATH, out)
    build_supplement_v9.build(results, out, cohort)


if __name__ == "__main__":
    main()
