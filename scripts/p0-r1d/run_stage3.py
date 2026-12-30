#!/usr/bin/env python3
"""run_stage3.py -- p0-r1d stage 3: rebuild the supplement only.

Adds Table S12.9 (gaps within each hospital, from p0-r1f r1_by_source.json),
rows 18-19 of DEVIATIONS.md to Table S6, and short hospital names in S12.
Leaves Tables 4-6 and Figure 4 untouched in runs/paper0/p0-r1d/out/.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402
import build_supplement_v9  # noqa: E402


def main():
    src = U.S(U.REAL_RESULTS)
    assert src.sha256 == U.REAL_RESULTS_SHA256, src.sha256
    r1f = U.S(U.R1F_BY_SOURCE)
    assert r1f.sha256 == U.R1F_SHA256, r1f.sha256
    build_supplement_v9.build(U.REAL_RESULTS, U.OUT2_DIR, U.COHORT_COUNTS,
                              r1f_rel=U.R1F_BY_SOURCE)


if __name__ == "__main__":
    main()
