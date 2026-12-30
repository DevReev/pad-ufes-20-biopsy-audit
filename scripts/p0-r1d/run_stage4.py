#!/usr/bin/env python3
"""run_stage4.py -- p0-r1d stage 4: wording fixes, supplement and Fig 4 only.

No number changes. Tables 4-6 are not rebuilt. Row 20 of DEVIATIONS.md is
added to Table S6 of the supplement.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402
import build_fig4  # noqa: E402
import build_supplement_v9  # noqa: E402


def main():
    src = U.S(U.REAL_RESULTS)
    assert src.sha256 == U.REAL_RESULTS_SHA256, src.sha256
    r1f = U.S(U.R1F_BY_SOURCE)
    assert r1f.sha256 == U.R1F_SHA256, r1f.sha256
    build_fig4.build(U.REAL_RESULTS, U.F6A_PATH, U.OUT2_DIR)
    build_supplement_v9.build(U.REAL_RESULTS, U.OUT2_DIR, U.COHORT_COUNTS,
                              r1f_rel=U.R1F_BY_SOURCE)


if __name__ == "__main__":
    main()
