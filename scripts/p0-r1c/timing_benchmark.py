#!/usr/bin/env python3
"""Timing benchmark for the p0-r1c recheck bootstrap on synthetic scores.

Synthetic only (no dataset content).  Measures one cell (6 cells = clip, convnext,
dinov2 x max, mean) at the full protocol draw count on n = 2040 synthetic patients.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recheck_core as rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2040)
    ap.add_argument("--draws", type=int, default=rc.BOOT_DRAWS)
    ap.add_argument("--sources", type=int, default=8)
    ap.add_argument("--out", default="runs/paper0/p0-r1c/timing.json")
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    n = args.n
    patients = [f"P{i:05d}" for i in range(n)]
    pos = np.zeros(n, dtype=bool)
    pos[: int(0.1 * n)] = True
    neg = ~pos
    ret = np.zeros(n, dtype=bool)
    ret[200:500] = True
    rem = neg & ~ret
    any_bio = pos | ret
    src_names = [f"src{i}" for i in range(args.sources)]
    src = np.array(rng.choice(src_names, size=n), dtype=object)
    n_images = rng.integers(1, 16, n)
    band_ids = rc.band_index_array(n_images)
    src_names_sorted = sorted(set(src.tolist()))
    src_code = {s: i for i, s in enumerate(src_names_sorted)}
    sc = np.array([src_code[s] for s in src.tolist()], dtype=np.int64)
    bands_src_ids = np.where(band_ids >= 0,
                             band_ids * max(1, len(src_names_sorted)) + sc, -1)
    state = {
        "patients": patients, "pidx": {p: i for i, p in enumerate(patients)},
        "pos": pos, "neg": neg, "retained": ret, "removed": rem, "any_bio": any_bio,
        "source_patient": src,
        "n_images": n_images,
        "n_biopsied_images": rng.integers(0, 4, n),
        "band_ids": band_ids, "bands_src_ids": bands_src_ids,
    }
    A = rng.normal(size=(10, n)) + pos * 1.5
    C = rng.normal(size=(10, n)) + pos * 0.7
    B = np.where(any_bio, A + rng.normal(0, 0.2, (10, n)), np.nan)
    Cbio = np.where(any_bio, C + rng.normal(0, 0.2, (10, n)), np.nan)
    S = rng.normal(size=(10, 10, n)) + pos * 1.0
    Simg = rng.normal(size=(10, 10, n)) + pos * 0.8
    t = time.time()
    W = rc.build_bootstrap_weights(n, draws=args.draws)
    t_w = time.time() - t
    t = time.time()
    res = rc.compute_cell("dinov2__max", 0,
                          {"A": A, "C": C, "B": B, "Cbio": Cbio, "S": S, "Simg": Simg},
                          state, W, 10)
    dt = time.time() - t
    out = {
        "n_patients": n, "bootstrap_draws": args.draws, "sources": args.sources,
        "weights_build_s": t_w, "one_cell_single_process_s": dt,
        "projected_6_cells_single_process_s": dt * 6,
        "projected_6_cells_4_workers_s": dt * 6 / 4,
        "synthetic": True,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
