#!/usr/bin/env python3
"""run_stage5.py -- p0-r1d stage 5: rebuild the supplement only.

Adds Table S12.10 (chosen penalties, from p0-r1g r1_penalties.json), row 21
of DEVIATIONS.md to Table S6, and updates the S12 intro range. Tables 4-6
and Figure 4 are left untouched in runs/paper0/p0-r1d/out/.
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
    r1g = U.S(U.R1G_PENALTIES)
    assert r1g.sha256 == U.R1G_SHA256, r1g.sha256
    build_supplement_v9.build(U.REAL_RESULTS, U.OUT2_DIR, U.COHORT_COUNTS,
                              r1f_rel=U.R1F_BY_SOURCE,
                              r1g_rel=U.R1G_PENALTIES)


if __name__ == "__main__":
    main()
