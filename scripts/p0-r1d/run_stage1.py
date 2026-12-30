#!/usr/bin/env python3
"""run_stage1.py -- run the whole p0-r1d stage 1 build (synthetic data)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import synth_data  # noqa: E402
import build_tables  # noqa: E402
import build_fig4  # noqa: E402
import build_supplement_v9  # noqa: E402
import r1d_util as U  # noqa: E402


def main():
    synth_data.main()
    out = U.SYNTH_DIR
    results = U.DEFAULT_RESULTS
    build_tables.build(results, out)
    build_fig4.build(results, U.F6A_PATH, out)
    build_supplement_v9.build(results, out)


if __name__ == "__main__":
    main()
