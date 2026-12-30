#!/usr/bin/env python3
"""p0-r1g: ISIC 2020 chosen penalties from the saved p0-r1b shards (no fitting).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
RESEARCH ONLY - NON-COMMERCIAL

One private offline Kaggle CPU kernel. Reads the 30 private p0-r1b shard files
and the p0-r1a cohort table only for labels/biopsy flags in the primary gap
split; output is aggregate-only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL"
TASK_ID = "p0-r1g"
LAMBDAS = [float(10.0 ** k) for k in range(-6, 5)]
ENCODERS = ("dinov2", "clip", "convnext")
POOLINGS = ("max", "mean")
ARMS = ("A", "C", "S", "Simg")
PARTS = tuple("p0-r1-split-%02d" % i for i in range(1, 11))
COHORT_SHA = "ff577f8279df4bff17337f2897a91d604d868de584c5a8b60f0eb24459fb20b7"
COHORT_BYTES = 7165893
PRIMARY = "dinov2__max"
EXPECTED = {
 "shard-clip-p0-r1-split-01.npz": {
  "bytes": 724881,
  "encoder": "clip",
  "partition": "p0-r1-split-01",
  "sha256": "a1a2dc1d82c660ab8bf248015568f88d4c02312df8c86e4c22e5b795be7b2dff"
 },
 "shard-clip-p0-r1-split-02.npz": {
  "bytes": 725018,
  "encoder": "clip",
  "partition": "p0-r1-split-02",
  "sha256": "7c9833e01c777b8b7c37fd590eb170432c76b8da8745fedb7899033078cc2164"
 },
 "shard-clip-p0-r1-split-03.npz": {
  "bytes": 724542,
  "encoder": "clip",
  "partition": "p0-r1-split-03",
  "sha256": "1b3b295d129d61a97d0d538329e269507c2a64e4c6081e65908aafc2bf24452c"
 },
 "shard-clip-p0-r1-split-04.npz": {
  "bytes": 724453,
  "encoder": "clip",
  "partition": "p0-r1-split-04",
  "sha256": "e6092808b52b82a8fe377e8e7da13fd654700d2f715597b21e9488c034f9b08e"
 },
 "shard-clip-p0-r1-split-05.npz": {
  "bytes": 724506,
  "encoder": "clip",
  "partition": "p0-r1-split-05",
  "sha256": "72b78e81cf8491677c6fef88e217e9069b5db7942bfdff73056d66477c2933bb"
 },
 "shard-clip-p0-r1-split-06.npz": {
  "bytes": 724922,
  "encoder": "clip",
  "partition": "p0-r1-split-06",
  "sha256": "eca0f7141a1ee04746ece112204e64f36fe353deb75ec69009be635b7954496d"
 },
 "shard-clip-p0-r1-split-07.npz": {
  "bytes": 723948,
  "encoder": "clip",
  "partition": "p0-r1-split-07",
  "sha256": "cef98fd9df392308eddbb5c9fa83dcb4a2dcc1587ac47fa87fac0a47d10a158c"
 },
 "shard-clip-p0-r1-split-08.npz": {
  "bytes": 724890,
  "encoder": "clip",
  "partition": "p0-r1-split-08",
  "sha256": "15dfb1b0e661e19ae26aa67ce32976cabb794e664b3319bf8c49707b70dbdb44"
 },
 "shard-clip-p0-r1-split-09.npz": {
  "bytes": 724928,
  "encoder": "clip",
  "partition": "p0-r1-split-09",
  "sha256": "bd30ca08f5f93b5e4eeac3fc818645fd816316339e3b388234dd1345109c3323"
 },
 "shard-clip-p0-r1-split-10.npz": {
  "bytes": 724384,
  "encoder": "clip",
  "partition": "p0-r1-split-10",
  "sha256": "a14245dea6090c13ca0082ce3b57ced692bb26122277039696d36e463da7656f"
 },
 "shard-convnext-p0-r1-split-01.npz": {
  "bytes": 724711,
  "encoder": "convnext",
  "partition": "p0-r1-split-01",
  "sha256": "732a79286a0841b5efcb7c29147098febfa9d8d4297c4bc66e6c13c6ed6db545"
 },
 "shard-convnext-p0-r1-split-02.npz": {
  "bytes": 724600,
  "encoder": "convnext",
  "partition": "p0-r1-split-02",
  "sha256": "261dbc5ce3284e8c2bf85429da9d3320724f912e6c930f60ed92c8a41ded18be"
 },
 "shard-convnext-p0-r1-split-03.npz": {
  "bytes": 726643,
  "encoder": "convnext",
  "partition": "p0-r1-split-03",
  "sha256": "1a8b3756f4201a0842b898f49fbdee8e07be129b7c0c91d886d5da65c985360b"
 },
 "shard-convnext-p0-r1-split-04.npz": {
  "bytes": 725910,
  "encoder": "convnext",
  "partition": "p0-r1-split-04",
  "sha256": "3face342a355e346bd9f1a3337e4f6534bce974fefb7c10d6ba8bf42423d97c2"
 },
 "shard-convnext-p0-r1-split-05.npz": {
  "bytes": 725248,
  "encoder": "convnext",
  "partition": "p0-r1-split-05",
  "sha256": "8411864a11ea068006a4a736f890574159b3777b770d7283df86e648059d02ff"
 },
 "shard-convnext-p0-r1-split-06.npz": {
  "bytes": 724548,
  "encoder": "convnext",
  "partition": "p0-r1-split-06",
  "sha256": "2c6f818e3e16f81d6c7d87d7d5e114dfa4d5513076a7d24209dab42c21dfd8ff"
 },
 "shard-convnext-p0-r1-split-07.npz": {
  "bytes": 725373,
  "encoder": "convnext",
  "partition": "p0-r1-split-07",
  "sha256": "c2a65c832dc2e1218405587b873068170e1c0e94ebfebfa288abdfe26939ab4c"
 },
 "shard-convnext-p0-r1-split-08.npz": {
  "bytes": 725129,
  "encoder": "convnext",
  "partition": "p0-r1-split-08",
  "sha256": "1ebca70cf16ee5ef6bad11aa150a94e735119003363a49b7424c079fc00462bb"
 },
 "shard-convnext-p0-r1-split-09.npz": {
  "bytes": 723250,
  "encoder": "convnext",
  "partition": "p0-r1-split-09",
  "sha256": "fccb704a2a9898068d6139f2b5e8521344c235db2b13f3a91b111978333c6a38"
 },
 "shard-convnext-p0-r1-split-10.npz": {
  "bytes": 725813,
  "encoder": "convnext",
  "partition": "p0-r1-split-10",
  "sha256": "8b6e6bbd2f31176fcd07cd4e5a970cf605711b069889991e5de9c9f5eacc20a2"
 },
 "shard-dinov2-p0-r1-split-01.npz": {
  "bytes": 725221,
  "encoder": "dinov2",
  "partition": "p0-r1-split-01",
  "sha256": "ed5f7170fd621c9a5a82e9f8123c0d30371ff346368d2f029c7272b4873d86a0"
 },
 "shard-dinov2-p0-r1-split-02.npz": {
  "bytes": 724762,
  "encoder": "dinov2",
  "partition": "p0-r1-split-02",
  "sha256": "f001636a40f54d260aa78efd12e57328aa68f1be99d449ac99fc19e153d4cd12"
 },
 "shard-dinov2-p0-r1-split-03.npz": {
  "bytes": 727182,
  "encoder": "dinov2",
  "partition": "p0-r1-split-03",
  "sha256": "a46543e230095060737e3431280909324e6c9c0fd9537cfc548e1db60dd5777d"
 },
 "shard-dinov2-p0-r1-split-04.npz": {
  "bytes": 725969,
  "encoder": "dinov2",
  "partition": "p0-r1-split-04",
  "sha256": "fb8adbe1f371458244b12fb7cf18be1e9848a0bb246d8cfa0bbeb9a8453cc619"
 },
 "shard-dinov2-p0-r1-split-05.npz": {
  "bytes": 725391,
  "encoder": "dinov2",
  "partition": "p0-r1-split-05",
  "sha256": "786537c84bee10531e03996b471841c0fbe289e325df5e173fd28a3477045f47"
 },
 "shard-dinov2-p0-r1-split-06.npz": {
  "bytes": 725183,
  "encoder": "dinov2",
  "partition": "p0-r1-split-06",
  "sha256": "f248f1fdc486b52c10ebd1947d58ced5a2dc9cba5bd767d333c6b15eaea5211b"
 },
 "shard-dinov2-p0-r1-split-07.npz": {
  "bytes": 725370,
  "encoder": "dinov2",
  "partition": "p0-r1-split-07",
  "sha256": "75af475ac80ba4060b9f5a68e8e849afa975f8ede68bd0a266a70ece8ff3f05e"
 },
 "shard-dinov2-p0-r1-split-08.npz": {
  "bytes": 725452,
  "encoder": "dinov2",
  "partition": "p0-r1-split-08",
  "sha256": "7d535a5ceb0f657e0048cf416af5c91334f4630c53b1cf4268ce644467d454e7"
 },
 "shard-dinov2-p0-r1-split-09.npz": {
  "bytes": 725326,
  "encoder": "dinov2",
  "partition": "p0-r1-split-09",
  "sha256": "53302b1ed36b791a1b778d8f85d66c250a2a10b577e56629098db773eceb184a"
 },
 "shard-dinov2-p0-r1-split-10.npz": {
  "bytes": 726623,
  "encoder": "dinov2",
  "partition": "p0-r1-split-10",
  "sha256": "b33f5fbb5b8d17287e9b8af3021a03fba38a312d0f53a770846567277c348e40"
 }
}


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_all(root, name):
    return [p for p in Path(root).rglob(name) if p.is_file()]


def auroc_pair(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return None
    ns = np.sort(neg)
    rl = np.searchsorted(ns, pos, side="left").astype(np.float64)
    rr = np.searchsorted(ns, pos, side="right").astype(np.float64)
    return float(np.sum(rl + 0.5 * (rr - rl))) / (
        float(pos.size) * float(neg.size))


def read_cohort(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    plab, pbio = {}, {}
    n_img = 0
    for r in rows:
        n_img += 1
        pid = str(r["patient_id"])
        plab[pid] = max(plab.get(pid, 0),
                        1 if int(float(r["target"])) != 0 else 0)
        pbio[pid] = max(pbio.get(pid, 0),
                        1 if int(float(r["biopsied"])) != 0 else 0)
    patients = sorted(plab)
    labels = np.array([plab[p] for p in patients], dtype=np.int64)
    bio = np.array([pbio[p] for p in patients], dtype=np.int64)
    if n_img != 32231 or len(patients) != 2040 or int(labels.sum()) != 423:
        raise RuntimeError("cohort_counts_mismatch")
    if int(((labels == 0) & (bio == 1)).sum()) != 476:
        raise RuntimeError("retained_count_mismatch")
    if int(((labels == 0) & (bio == 0)).sum()) != 1141:
        raise RuntimeError("removed_count_mismatch")
    return patients, labels, bio


def load_shard(path):
    with np.load(str(path), allow_pickle=False) as z:
        out = {
            "patient_ids": [str(x) for x in z["patient_ids"].tolist()],
            "cells": [str(x) for x in z["cells"].tolist()],
            "scores_A": np.asarray(z["scores_A"], dtype=np.float64),
            "scores_C": np.asarray(z["scores_C"], dtype=np.float64),
            "meta": json.loads(str(z["meta"].item())),
        }
    return out


def penalty_stats(values):
    vals = [float(x) for x in values]
    dist = {}
    for lam in LAMBDAS:
        key = ("%g" % lam)
        dist[key] = int(sum(1 for v in vals if abs(v - lam) <= 1e-15 * max(1.0, abs(lam))))
    if sum(dist.values()) != len(vals):
        raise RuntimeError("penalty_value_not_in_grid")
    return {
        "n_fits": int(len(vals)),
        "smallest_penalty": float(LAMBDAS[0]),
        "smallest_count": int(dist["%g" % LAMBDAS[0]]),
        "largest_penalty": float(LAMBDAS[-1]),
        "largest_count": int(dist["%g" % LAMBDAS[-1]]),
        "distribution": dist,
    }


def main():
    t0 = time.time()
    inp = Path(os.environ.get("R1G_INPUT_ROOT", "/kaggle/input"))
    work = Path(os.environ.get("R1G_WORK_DIR", "/kaggle/working"))
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    found = {}
    for short, pin in EXPECTED.items():
        hits = find_all(inp, short)
        if len(hits) != 1:
            raise RuntimeError("shard_match_count %s %d" % (short, len(hits)))
        p = hits[0]
        size = p.stat().st_size
        sha = sha256_file(p)
        if size != int(pin["bytes"]) or sha != pin["sha256"]:
            raise RuntimeError("shard_pin_mismatch %s" % short)
        found[short] = p
    if len(found) != 30:
        raise RuntimeError("shard_count")
    cp = find_all(inp, "cohort.csv")
    if len(cp) != 1:
        raise RuntimeError("cohort_match_count")
    cp = cp[0]
    if cp.stat().st_size != COHORT_BYTES or sha256_file(cp) != COHORT_SHA:
        raise RuntimeError("cohort_pin_mismatch")
    patients, labels, bio = read_cohort(cp)
    shards = {}
    for short, p in found.items():
        shards[short] = load_shard(p)

    def shard_for(enc, part):
        return shards["shard-%s-%s.npz" % (enc, part)]

    penalties = {}
    totals_ok = True
    for enc in ENCODERS:
        penalties[enc] = {}
        for pooling in POOLINGS:
            penalties[enc][pooling] = {}
            for arm in ARMS:
                vals = []
                mixed = 0
                for part in PARTS:
                    sh = shard_for(enc, part)
                    li = sh["meta"]["lambda_info"][arm]
                    if arm in ("A", "C"):
                        folds = [float(li[str(f)][pooling]["lambda"])
                                 for f in range(5)]
                        vals.extend(folds)
                        if len(set(folds)) > 1:
                            mixed += 1
                    else:
                        for d in range(10):
                            folds = [float(li[str(d)][str(f)][pooling]["lambda"])
                                     for f in range(5)]
                            vals.extend(folds)
                            if len(set(folds)) > 1:
                                mixed += 1
                expected_n = 50 if arm in ("A", "C") else 500
                if len(vals) != expected_n:
                    totals_ok = False
                    raise RuntimeError("penalty_total_mismatch %s %s %s %d" % (
                        enc, pooling, arm, len(vals)))
                st = penalty_stats(vals)
                st["total_outer_fold_fits"] = int(len(vals))
                st["expected_total"] = int(expected_n)
                st["total_matches"] = bool(len(vals) == expected_n)
                if arm in ("A", "C"):
                    st["partitions_with_more_than_one_penalty"] = int(mixed)
                    st["mixed_denominator"] = 10
                else:
                    st["partition_draw_pairs_with_more_than_one_penalty"] = int(mixed)
                    st["mixed_denominator"] = 100
                penalties[enc][pooling][arm] = st

    prim_split = {}
    for arm in ("A", "C"):
        single_gaps, mixed_gaps = [], []
        for part in PARTS:
            sh = shard_for("dinov2", part)
            ci = sh["cells"].index(PRIMARY)
            if sh["patient_ids"] != patients:
                raise RuntimeError("patient_order_mismatch")
            sc = sh["scores_" + arm][ci]
            pos = np.flatnonzero(labels == 1)
            nall = np.flatnonzero(labels == 0)
            nret = np.flatnonzero((labels == 0) & (bio == 1))
            a_all = auroc_pair(sc[pos], sc[nall])
            a_ret = auroc_pair(sc[pos], sc[nret])
            gap = float(a_all - a_ret)
            li = sh["meta"]["lambda_info"][arm]
            folds = [float(li[str(f)]["max"]["lambda"]) for f in range(5)]
            kind = "mixed" if len(set(folds)) > 1 else "single"
            if kind == "single":
                single_gaps.append(gap)
            else:
                mixed_gaps.append(gap)
        prim_split[arm] = {
            "arm": arm,
            "cell": PRIMARY,
            "n_partitions_single_penalty": int(len(single_gaps)),
            "n_partitions_mixed_penalties": int(len(mixed_gaps)),
            "mean_gap_single_penalty_partitions": (
                float(np.mean(single_gaps)) if single_gaps else None),
            "mean_gap_mixed_penalty_partitions": (
                float(np.mean(mixed_gaps)) if mixed_gaps else None),
        }

    result = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID, "created_utc": utcnow(),
        "description": ("Chosen penalties (lambda) of outer-fold fits recorded "
                        "in the 30 p0-r1b shards, plus primary-cell gap split "
                        "by single vs mixed penalties; aggregates only"),
        "inputs": {
            "n_shards": 30, "shard_pins": EXPECTED,
            "cohort": {"bytes": COHORT_BYTES, "sha256": COHORT_SHA},
        },
        "penalties": penalties,
        "primary_gap_split": prim_split,
        "checks": {
            "shard_hashes_and_bytes_match_p0_r1b_record": True,
            "n_shards": 30,
            "totals_match_10x5_and_10x5x10": bool(totals_ok),
            "penalty_grid": LAMBDAS,
            "cohort_counts_asserted": True,
        },
        "elapsed_s": round(float(time.time() - t0), 3),
    }
    (out_dir / "r1_penalties.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "elapsed_s": result["elapsed_s"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
