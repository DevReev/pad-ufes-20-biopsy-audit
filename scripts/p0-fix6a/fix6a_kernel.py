#!/usr/bin/env python3
"""fix6a_kernel.py -- Paper 0 p0-fix6a VM runner (private Kaggle CPU kernel).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-10)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Runs DEVIATIONS row 9(b) Arm S (size-matched training control) on the VM:
  * reads metadata, features and fix1 label-free score files only on the VM;
  * refits Arm C on all images (fix5a code path) for the like-for-like gap;
  * fits Arm S for 20 draws per partition (cut to 10 for all cells if the
    run timed on p0-split-01 would exceed 2 h, decided before any AUROC);
  * saves per-partition progress so a crash loses little;
  * writes aggregate results, tables, verify and a compact per-draw
    label-free score file under out/.

No labels, metadata, features or images are written to disk by this kernel
except the aggregate ids inside the label-free score npz (patient_id, score).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import rob_engine as E
import fix5a_analysis as A5
import fix6a_analysis as A

TASK_ID = A.TASK_ID
HEADER = A.POST_PROTOCOL_HEADER
BANNER = A.BANNER
STAMP = A.STAMP

REDUCE_IF_FULL_GT_S = 7200.0
KEEP_RESERVE_S = 900.0
GATE_SAFETY = 1.10


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_text(path, text):
    A.write_text_atomic(path, text)
    return A.sha256_file(path)


# --------------------------------------------------------------------------- #
# Input discovery / pin verification
# --------------------------------------------------------------------------- #
def find_metadata_file(input_root):
    hits = [p for p in Path(input_root).rglob("metadata.csv") if p.is_file()]
    if len(hits) != 1:
        raise E.EvalError("metadata_file_match_count", {"n": len(hits)})
    return hits[0]


def find_named_file(input_root, basename):
    hits = [p for p in Path(input_root).rglob(str(basename)) if p.is_file()]
    if len(hits) != 1:
        raise E.EvalError("input_file_match_count",
                          {"basename": str(basename), "n": len(hits)})
    return hits[0]


def load_metadata(meta_path, embed):
    raw = Path(meta_path).read_bytes()
    pins = embed.get("metadata_pins") or {}
    if embed.get("enforce_pins", True):
        if pins.get("bytes") is not None and len(raw) != int(pins["bytes"]):
            raise E.EvalError("metadata_bytes_mismatch", {"observed": len(raw)})
        sha = A.sha256_bytes(raw)
        if pins.get("sha256") and sha != str(pins["sha256"]).lower():
            raise E.EvalError("metadata_sha256_mismatch", {"observed": sha})
    text = raw.decode("utf-8-sig")
    parsed = E.parse_metadata(text)
    if embed.get("enforce_pins", True):
        E.verify_frozen_metadata(parsed["summary"])
    records = parsed["records"]
    info = {
        "bytes": int(len(raw)), "sha256": A.sha256_bytes(raw),
        "n_images": int(parsed["summary"]["n_images"]),
        "n_patients": int(parsed["summary"]["n_patients"]),
        "class_counts": dict(parsed["summary"].get("class_counts", {})),
        "columns_read": ["patient_id", "img_id", "diagnostic", "biopsed"],
        "fitzpatrick_column_read": False,
        "region_column_read": False,
    }
    return records, info


def load_features(input_root, backbone, pin, synthetic_dim=None):
    path = find_named_file(input_root, pin["file"])
    size = int(path.stat().st_size)
    sha = A.sha256_file(path)
    if pin.get("bytes") is not None and size != int(pin["bytes"]):
        raise E.EvalError("feature_file_bytes_mismatch", {
            "backbone": backbone, "observed": size,
            "expected": int(pin["bytes"])})
    if sha != str(pin["sha256"]).lower():
        raise E.EvalError("feature_file_sha256_mismatch", {
            "backbone": backbone, "observed": sha})
    with np.load(str(path), allow_pickle=False) as z:
        if "embed" not in z.files:
            raise E.EvalError("feature_key_missing", {"keys": sorted(z.files)})
        arr = np.asarray(z["embed"])
        n_done = (int(np.asarray(z["n_done"]).ravel()[0])
                  if "n_done" in z.files else None)
    dim = int(pin["dim"])
    want_shape = (int(E.N_IMAGES), dim)
    if arr.ndim != 2 or tuple(int(x) for x in arr.shape) != want_shape:
        raise E.EvalError("feature_shape_mismatch", {
            "backbone": backbone, "shape": [int(x) for x in arr.shape]})
    if n_done is not None and n_done != int(E.N_IMAGES):
        raise E.EvalError("feature_n_done_mismatch", {"observed": n_done})
    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise E.EvalError("feature_non_finite", {"backbone": backbone})
    return arr64, {"file": str(pin["file"]), "bytes": size, "sha256": sha,
                   "shape": [int(x) for x in arr.shape],
                   "dtype": str(arr.dtype)}


def load_fix1_scores(input_root, embed):
    expected = embed["expected"]["score_files"]
    found = {}
    for p in Path(input_root).rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        stem = None
        if name.endswith(".bin"):
            stem = name[:-4]
        elif name.endswith(".csv.gz"):
            stem = name[:-len(".csv.gz")]
        if stem in expected:
            if stem in found:
                raise E.EvalError("fix1_score_file_duplicate",
                                  {"config_id": stem})
            found[stem] = p
    missing = sorted(cid for cid in expected if cid not in found)
    if missing:
        raise E.EvalError("fix1_score_file_missing",
                          {"n_missing": len(missing), "sample": missing[:5]})
    out = {}
    for cid in sorted(expected):
        p = found[cid]
        exp = expected[cid]
        size = int(p.stat().st_size)
        sha = A.sha256_file(p)
        if exp.get("bytes") is not None and size != int(exp["bytes"]):
            raise E.EvalError("fix1_score_bytes_mismatch",
                              {"config_id": cid, "observed": size})
        if sha != str(exp["sha256"]).lower():
            raise E.EvalError("fix1_score_sha_mismatch",
                              {"config_id": cid, "observed": sha})
        parsed = E.read_scores_csv_gz(p)
        bb, salt, pooling = cid.split("__")
        pids_A = [str(x) for x in parsed["arms"]["A"][0]]
        scores_A = np.asarray(parsed["arms"]["A"][1], dtype=np.float64)
        pids_AR = [str(x) for x in parsed["arms"]["A_restricted"][0]]
        scores_AR = np.asarray(parsed["arms"]["A_restricted"][1],
                               dtype=np.float64)
        if len(pids_A) != E.N_PATIENTS or len(pids_AR) != E.N_BIOPSIED_PATIENTS:
            raise E.EvalError("fix1_score_arm_counts", {"config_id": cid})
        amap = dict(zip(pids_A, scores_A.tolist()))
        diff = max(abs(amap[str(p)] - float(sc))
                   for p, sc in zip(pids_AR, scores_AR))
        if diff != 0.0:
            raise E.EvalError("fix1_A_restricted_not_equal_A", {
                "config_id": cid, "max_abs_diff": float(diff)})
        out[cid] = {"sha256": sha, "bytes": size,
                    "pids": pids_A, "scores": scores_A}
    return out


def canonical_patient_order(records):
    labels_full = {}
    biopsied = {}
    for r in records:
        p = str(r["patient_id"])
        labels_full[p] = max(labels_full.get(p, 0), int(r["label"]))
        biopsied[p] = bool(biopsied.get(p, False) or int(r["biopsied"]) == 1)
    canon = sorted(labels_full)
    y = np.array([labels_full[p] for p in canon], dtype=np.int64)
    b = np.array([biopsied[p] for p in canon], dtype=bool)
    return canon, y, b


def reindex_scores(pids, scores, canon, name):
    m = {str(p): float(s) for p, s in zip(pids, scores)}
    if len(m) != len(pids):
        raise E.EvalError("score_pids_duplicate", {"name": name})
    if set(m) != set(canon):
        raise E.EvalError("score_pids_set_mismatch", {"name": name})
    return np.array([m[p] for p in canon], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Fork workers: Arm C (fix5a code path) and Arm S
# --------------------------------------------------------------------------- #
_C_STATE = {}
_S_STATE = {}


def _c_task(task):
    bb, pooling = task
    st = _C_STATE
    r = A5.run_c_config(
        st["features"][bb], st["records"], salt=st["salt"], pooling=pooling,
        backbone=bb, expected_dim=st["dim"][bb], workers=1,
        deadline_ts=None, enforce_pins=False, progress=None)
    return {"backbone": bb, "pooling": pooling,
            "pids": [str(p) for p in r["pids_C_all"]],
            "scores": np.asarray(r["scores_C_all"], dtype=np.float64),
            "auroc_C_biop": float(r["auroc_C_biop"]),
            "lambda_by_fold": [float(e["lambda"])
                               for e in r["lambda_by_fold"]]}


def _s_task(task):
    bb, pooling, draw = task
    st = _S_STATE
    r = A.run_s_config(
        st["X"][bb], st["y_img"], st["pids_img"], st["folds_img"], st["masks"],
        st["plan"], st["salt"], int(draw), pooling=pooling)
    return {"backbone": bb, "pooling": pooling, "draw": int(draw),
            "pids": r["pids"], "scores": r["scores"], "lambdas": r["lambdas"],
            "fold_info": r["fold_info"]}


def _parallel_map(fn, tasks, workers):
    if int(workers) <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    import concurrent.futures
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers),
                                                mp_context=ctx)
    try:
        return list(ex.map(fn, tasks))
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# --------------------------------------------------------------------------- #
# One partition: Arm C (6 cells) + Arm S (6 cells x n_draws), progress saved
# --------------------------------------------------------------------------- #
def compute_partition(records, features, fix1_scores, canon, salt, n_draws,
                      workers, dim_by_bb, emit):
    t0 = time.time()
    plan = A.build_partition_plan(records, salt, n_draws)
    masks = A.build_s_row_masks(records, salt, plan, n_draws)
    mask_checks = A.check_s_masks(plan, masks)
    for f, chk in mask_checks.items():
        for k in ("s_patient_count_equals_armC",
                  "s_negative_count_equals_armC",
                  "no_test_patient_in_training", "positive_rows_equal_armC",
                  "drawn_from_training_negatives", "drawn_without_replacement",
                  "added_rows_are_negative_patients"):
            if not chk[k]:
                raise E.EvalError("arm_s_mask_check_failed", {
                    "salt": salt, "fold": f, "check": k})
    # ---- Arm C (all-image scoring; fix5a code path) ----
    _C_STATE.clear()
    _C_STATE.update({"features": features, "records": records,
                     "salt": salt, "dim": dict(dim_by_bb)})
    c_tasks = [(bb, pl) for bb in A.REFERENCE_BACKBONES
               for pl in A.POOLINGS]
    c_res = _parallel_map(_c_task, c_tasks, workers)
    _C_STATE.clear()
    scores_C = np.full((len(A.CELLS), len(canon)), np.nan, dtype=np.float64)
    for r in c_res:
        key = "%s__%s" % (r["backbone"], r["pooling"])
        scores_C[A.CELLS.index(key)] = reindex_scores(
            r["pids"], r["scores"], canon, "C__%s__%s" % (key, salt))
    if not np.all(np.isfinite(scores_C)):
        raise E.EvalError("scores_C_non_finite", {"salt": salt})
    # ---- Arm S ----
    _S_STATE.clear()
    _S_STATE.update({
        "X": features,
        "y_img": masks["y_img"], "pids_img": masks["pids_img"],
        "folds_img": masks["folds_img"], "masks": masks,
        "plan": plan, "salt": salt})
    s_tasks = [(bb, pl, d) for bb in A.REFERENCE_BACKBONES
               for pl in A.POOLINGS for d in range(int(n_draws))]
    s_res = _parallel_map(_s_task, s_tasks, workers)
    _S_STATE.clear()
    scores_S = np.full((len(A.CELLS), int(n_draws), len(canon)), np.nan,
                       dtype=np.float64)
    lambdas_S = np.full((len(A.CELLS), int(n_draws), int(E.N_FOLDS)),
                        np.nan, dtype=np.float64)
    for r in s_res:
        key = "%s__%s" % (r["backbone"], r["pooling"])
        ci = A.CELLS.index(key)
        d = int(r["draw"])
        scores_S[ci, d] = reindex_scores(
            r["pids"], r["scores"], canon,
            "S__%s__%s__%s__d%d" % (key, salt, salt, d))
        lambdas_S[ci, d] = np.asarray(r["lambdas"], dtype=np.float64)
    if not np.all(np.isfinite(scores_S)):
        raise E.EvalError("scores_S_non_finite", {"salt": salt})
    if not np.all(np.isfinite(lambdas_S)):
        raise E.EvalError("lambdas_S_non_finite", {"salt": salt})
    scores_A = np.full((len(A.CELLS), len(canon)), np.nan, dtype=np.float64)
    for bb in A.REFERENCE_BACKBONES:
        for pl in A.POOLINGS:
            cid = "%s__%s__%s" % (bb, salt, pl)
            key = "%s__%s" % (bb, pl)
            f1 = fix1_scores[cid]
            scores_A[A.CELLS.index(key)] = reindex_scores(
                f1["pids"], f1["scores"], canon, "A__" + cid)
    elapsed = float(time.time() - t0)
    emit("partition_done", salt=salt, elapsed_s=elapsed, n_draws=int(n_draws),
         workers=int(workers), mask_checks=mask_checks,
         n_negative_draw_k={str(f): int(plan["folds"][f]["k_draw"])
                            for f in sorted(plan["folds"])})
    return {
        "salt": str(salt), "n_draws": int(n_draws),
        "scores_A": scores_A, "scores_C": scores_C, "scores_S": scores_S,
        "lambdas_S": lambdas_S, "mask_checks": mask_checks,
        "elapsed_s": elapsed,
    }


def save_progress(path, result, canon):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(
        tmp, patient_ids=np.asarray(canon, dtype=object).astype(str),
        cells=np.asarray(A.CELLS, dtype=str),
        scores_A=result["scores_A"], scores_C=result["scores_C"],
        scores_S=result["scores_S"], lambdas_S=result["lambdas_S"],
        header=np.array(HEADER))
    os.replace(tmp, str(path))
    return {"path": path.name, "bytes": int(path.stat().st_size),
            "sha256": A.sha256_file(path)}


def load_progress(path, canon, n_draws):
    with np.load(str(path), allow_pickle=False) as z:
        pids = [str(x) for x in z["patient_ids"].tolist()]
        if pids != list(canon):
            raise E.EvalError("progress_patient_order_mismatch", {})
        cells = [str(x) for x in z["cells"].tolist()]
        if cells != list(A.CELLS):
            raise E.EvalError("progress_cells_mismatch", {})
        ss = np.asarray(z["scores_S"], dtype=np.float64)
        if ss.ndim != 3 or ss.shape[0] != len(A.CELLS) \
                or ss.shape[1] != int(n_draws) or ss.shape[2] != len(canon):
            raise E.EvalError("progress_scores_S_shape",
                              {"shape": list(ss.shape)})
        return {
            "scores_A": np.asarray(z["scores_A"], dtype=np.float64),
            "scores_C": np.asarray(z["scores_C"], dtype=np.float64),
            "scores_S": ss,
            "lambdas_S": np.asarray(z["lambdas_S"], dtype=np.float64),
        }


# --------------------------------------------------------------------------- #
# Synthetic smoke inputs (local tests only; never used with enforce_pins)
# --------------------------------------------------------------------------- #
def make_synthetic_inputs(seed=12345, n_patients=150, dim=8):
    rng = np.random.default_rng(int(seed))
    diags = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    records = []
    feats = []
    img_id = 0
    for i in range(int(n_patients)):
        pid = "PAT_%04d" % i
        n_img = 1 + int(i % 2 == 0)
        diag = diags[int(rng.integers(0, len(diags)))]
        positive = diag in ("BCC", "SCC", "MEL")
        biopsied = positive or (rng.random() < 0.22)
        for _ in range(n_img):
            img_id += 1
            bio = 1 if (biopsied and (positive or rng.random() < 0.8)) else 0
            records.append({"img_id": "IMG_%05d" % img_id, "patient_id": pid,
                            "diagnostic": diag, "label": int(positive),
                            "biopsied": int(bio)})
            feats.append(rng.normal(size=int(dim))
                         + (1.0 if positive else 0.0))
    features = {"dinov2ref": np.asarray(feats, dtype=np.float64),
                "clip": np.asarray(feats, dtype=np.float64) + 0.01,
                "convnext": np.asarray(feats, dtype=np.float64) + 0.02}
    canon, y, b = canonical_patient_order(records)
    fix1_scores = {}
    rng2 = np.random.default_rng(int(seed) + 1)
    for bb in A.REFERENCE_BACKBONES:
        for salt in A.P0_SALTS:
            for pl in A.POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pl)
                sc = rng2.random(len(canon)) + 0.5 * np.where(b, 0.2, 0.0)
                fix1_scores[cid] = {"pids": list(canon), "scores": sc,
                                    "sha256": "synthetic"}
    return records, features, fix1_scores, canon, {"synthetic": True}


# --------------------------------------------------------------------------- #
# Kernel entry point
# --------------------------------------------------------------------------- #
def stage_progress_from_input(input_root, progress_dir):
    """Copy any pulled progress files mounted as an input dataset (resume)."""
    input_root = Path(input_root)
    staged = 0
    if not input_root.is_dir():
        return staged
    for p in sorted(input_root.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        if name == "gate.json" or (name.startswith("part-")
                                    and name.endswith((".npz", ".json"))):
            dst = progress_dir / name
            if not dst.is_file():
                dst.write_bytes(p.read_bytes())
                staged += 1
    return staged


def kernel_main(embed):
    t_start = time.time()
    work_dir = Path(os.environ.get("FIX6A_WORK_DIR", "/kaggle/working"))
    input_root = Path(os.environ.get("FIX6A_INPUT_ROOT", "/kaggle/input"))
    out_dir = work_dir / "out"
    progress_dir = work_dir / "progress"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir.mkdir(parents=True, exist_ok=True)
    staged = 0 if bool(embed.get("synthetic")) else \
        stage_progress_from_input(input_root, progress_dir)
    events_path = out_dir / "fix6a_events.jsonl"
    synthetic = bool(embed.get("synthetic"))
    enforce_pins = bool(embed.get("enforce_pins", not synthetic))
    n_draws_planned = int(embed.get("n_draws_planned", A.N_DRAWS_PLANNED))
    n_boot = int(embed.get("n_boot", A.BOOT_N))
    seed = int(embed.get("seed", A.BOOT_SEED))
    alpha = float(embed.get("alpha", A.ALPHA))
    wall_cap_s = float(embed.get("wall_cap_s", 7200.0))
    deadline_ts = t_start + wall_cap_s
    workers = int(os.environ.get(
        "FIX6A_WORKERS", str(max(1, min(4, os.cpu_count() or 1)))))

    def emit(event, **kw):
        rec = {"event": str(event), "ts": _utc(), "task": TASK_ID,
               "header": HEADER, "banner": BANNER}
        rec.update(kw)
        with open(events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(A.py(rec), sort_keys=True, default=str) + "\n")
            fh.flush()

    emit("kernel_start", wall_cap_s=wall_cap_s, workers=workers,
         n_draws_planned=n_draws_planned, n_boot=n_boot, seed=seed,
         alpha=alpha, synthetic=synthetic, enforce_pins=enforce_pins,
         progress_files_staged=staged)

    # ---------------- load inputs ----------------
    if synthetic:
        records, features, fix1_scores, canon, meta_info = \
            make_synthetic_inputs(
                seed=12345,
                n_patients=int(embed.get("synthetic_n_patients", 150)))
        dim_by_bb = {bb: int(features[bb].shape[1])
                     for bb in A.REFERENCE_BACKBONES}
        meta_info = dict(meta_info)
        meta_info.update({"n_images": len(records), "n_patients": len(canon)})
        feature_info = {bb: {"file": "synthetic", "bytes": 0, "sha256": ""}
                        for bb in A.REFERENCE_BACKBONES}
    else:
        meta_path = find_metadata_file(input_root)
        records, meta_info = load_metadata(meta_path, embed)
        features = {}
        feature_info = {}
        for bb in A.REFERENCE_BACKBONES:
            X, finfo = load_features(input_root, bb,
                                     embed["feature_pins"][bb])
            features[bb] = X
            feature_info[bb] = finfo
            emit("features_loaded", backbone=bb, sha256=finfo["sha256"],
                 bytes=finfo["bytes"])
        fix1_scores = load_fix1_scores(input_root, embed)
        emit("fix1_scores_loaded", n_files=len(fix1_scores))
        dim_by_bb = {bb: A.BACKBONE_DIM[bb]
                     for bb in A.REFERENCE_BACKBONES}

    canon, labels_full, biopsied_pat = canonical_patient_order(records)
    pids_img = [str(r["patient_id"]) for r in records]
    if sorted(set(pids_img)) != canon:
        raise E.EvalError("canonical_patient_order_mismatch", {})
    cohort = {
        "n_images": int(len(records)), "n_patients": int(len(canon)),
        "n_positive_patients": int(labels_full.sum()),
        "n_negative_patients": int(len(canon) - labels_full.sum()),
        "n_biopsied_patients": int(biopsied_pat.sum()),
        "n_retained_negatives": int(((labels_full == 0)
                                     & biopsied_pat).sum()),
        "n_removed_negatives": int(((labels_full == 0)
                                    & (~biopsied_pat)).sum()),
        "n_biopsied_images": int(sum(int(r["biopsied"]) for r in records)),
    }
    emit("cohort_ready", cohort=cohort)

    # ---------------- partitions with progress + time gate ----------------
    gate_path = progress_dir / "gate.json"
    gate = None
    if gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        n_draws = int(gate["n_draws"])
        emit("gate_loaded", n_draws=n_draws, reduced=bool(gate["reduced"]))
    else:
        n_draws = int(n_draws_planned)

    results_by_salt = {}
    elapsed_by_salt = {}
    for salt in A.P0_SALTS:
        npz_path = progress_dir / ("part-%s.npz" % salt)
        json_path = progress_dir / ("part-%s.json" % salt)
        if npz_path.is_file() and json_path.is_file():
            pj = json.loads(json_path.read_text(encoding="utf-8"))
            if (pj.get("sha256") == A.sha256_file(npz_path)
                    and int(pj.get("n_draws", -1)) == int(n_draws)
                    and pj.get("salt") == salt):
                res = load_progress(npz_path, canon, n_draws)
                res["salt"] = salt
                res["n_draws"] = n_draws
                results_by_salt[salt] = res
                elapsed_by_salt[salt] = pj.get("elapsed_s")
                emit("partition_loaded", salt=salt)
                continue
        if time.time() > deadline_ts:
            raise E.EvalError("wall_clock_deadline", {"stage": "partition",
                                                     "salt": salt})
        if salt == A.P0_SALTS[0] and gate is None:
            # FIRST TIME ONE PARTITION at the planned draw count
            res = compute_partition(records, features, fix1_scores, canon,
                                    salt, n_draws, workers, dim_by_bb, emit)
            t1 = float(res["elapsed_s"])
            est_full = (t1 * len(A.P0_SALTS) * GATE_SAFETY
                        + float(KEEP_RESERVE_S))
            reduced = bool(est_full > float(REDUCE_IF_FULL_GT_S))
            if reduced:
                n_draws_used = int(A.N_DRAWS_REDUCED)
                res["scores_S"] = res["scores_S"][:, :n_draws_used, :]
                res["lambdas_S"] = res["lambdas_S"][:, :n_draws_used, :]
                res["n_draws"] = n_draws_used
                est_reduced = (t1 * (float(n_draws_used) / float(n_draws))
                               * len(A.P0_SALTS) * GATE_SAFETY
                               + float(KEEP_RESERVE_S))
            else:
                n_draws_used = int(n_draws)
                est_reduced = None
            gate = {
                "header": HEADER, "banner": BANNER, "task": TASK_ID,
                "decided_utc": _utc(),
                "rule": ("timed p0-split-01 with %d draws for all cells "
                         "(no AUROC computed); if estimated full-run seconds "
                         "= t1 * 10 * %.2f + %.0f reserve exceeds %.0f s, "
                         "draws cut to %d for ALL cells before any AUROC"
                         % (n_draws, GATE_SAFETY, KEEP_RESERVE_S,
                            REDUCE_IF_FULL_GT_S, A.N_DRAWS_REDUCED)),
                "n_draws_planned": int(n_draws),
                "t_partition_01_s": t1,
                "estimated_full_run_s": float(est_full),
                "estimated_reduced_run_s": est_reduced,
                "reduced": reduced,
                "n_draws": int(n_draws_used),
                "auroc_computed_before_decision": False,
            }
            A.write_json_atomic(gate_path, gate)
            n_draws = int(n_draws_used)
            emit("gate_decided", **gate)
        else:
            res = compute_partition(records, features, fix1_scores, canon,
                                    salt, n_draws, workers, dim_by_bb, emit)
        info = save_progress(npz_path, res, canon)
        pj = {"header": HEADER, "banner": BANNER, "task": TASK_ID,
              "salt": salt, "n_draws": int(n_draws),
              "sha256": info["sha256"], "bytes": info["bytes"],
              "elapsed_s": float(res["elapsed_s"]),
              "mask_checks": res["mask_checks"], "saved_utc": _utc()}
        A.write_json_atomic(json_path, pj)
        results_by_salt[salt] = load_progress(npz_path, canon, n_draws)
        results_by_salt[salt]["salt"] = salt
        results_by_salt[salt]["n_draws"] = n_draws
        elapsed_by_salt[salt] = float(res["elapsed_s"])
        emit("partition_saved", salt=salt, sha256=info["sha256"],
             bytes=info["bytes"])

    if gate is None:
        raise E.EvalError("gate_missing_after_partitions", {})
    mask_checks_by_salt = {}
    for salt in A.P0_SALTS:
        pj = json.loads((progress_dir / ("part-%s.json" % salt))
                        .read_text(encoding="utf-8"))
        mask_checks_by_salt[salt] = pj["mask_checks"]

    # ---------------- assemble per-partition score container ----------------
    per_partition = {}
    for salt in A.P0_SALTS:
        res = results_by_salt[salt]
        per_partition[salt] = {
            "pids": list(canon),
            "labels": labels_full.copy(),
            "biopsied": biopsied_pat.copy(),
            "scores_A": {cell: np.asarray(res["scores_A"][i],
                                          dtype=np.float64)
                         for i, cell in enumerate(A.CELLS)},
            "scores_C": {cell: np.asarray(res["scores_C"][i],
                                          dtype=np.float64)
                         for i, cell in enumerate(A.CELLS)},
            "scores_S": {cell: np.asarray(res["scores_S"][i],
                                          dtype=np.float64)
                         for i, cell in enumerate(A.CELLS)},
        }

    # fast-bootstrap-AUROC correctness smoke check vs sklearn on 3 draws
    fast_check = _fast_auroc_smoke(per_partition, canon, labels_full,
                                   biopsied_pat, n_boot, seed, n_draws)
    emit("fast_auroc_check", **fast_check)

    expected = None if synthetic else embed.get("expected")
    t_boot = time.time()
    est = A.assemble_estimates(
        per_partition, n_draws=n_draws, n_boot=n_boot, seed=seed, alpha=alpha,
        enforce_counts=not synthetic, expected=expected, workers=workers)
    boot_elapsed = float(time.time() - t_boot)
    emit("estimates_done", elapsed_s=boot_elapsed)

    # ---------------- training counts ----------------
    plans = {salt: A.build_partition_plan(records, salt, n_draws)
             for salt in A.P0_SALTS}
    training_counts = A.summarize_training_counts(plans)
    training_counts["by_fold"] = {
        salt: {str(f): {"A": plans[salt]["folds"][f]["counts_A"],
                        "C": plans[salt]["folds"][f]["counts_C"],
                        "S_mean_over_draws":
                            plans[salt]["folds"][f]["counts_S_mean"]}
               for f in sorted(plans[salt]["folds"])}
        for salt in A.P0_SALTS}

    # ---------------- checks ----------------
    checks = {}
    checks["arm_s_mask_checks"] = mask_checks_by_salt
    keys_all = ("s_patient_count_equals_armC", "s_negative_count_equals_armC",
                "no_test_patient_in_training", "positive_rows_equal_armC",
                "drawn_from_training_negatives", "drawn_without_replacement",
                "added_rows_are_negative_patients")
    checks["s_counts_equal_armc_all_pass"] = bool(all(
        mask_checks_by_salt[s][f]["s_patient_count_equals_armC"]
        and mask_checks_by_salt[s][f]["s_negative_count_equals_armC"]
        for s in A.P0_SALTS for f in mask_checks_by_salt[s]))
    checks["no_test_patient_all_pass"] = bool(all(
        mask_checks_by_salt[s][f]["no_test_patient_in_training"]
        for s in A.P0_SALTS for f in mask_checks_by_salt[s]))
    checks["arm_s_mask_checks_all_pass"] = bool(all(
        mask_checks_by_salt[s][f][k] for s in A.P0_SALTS
        for f in mask_checks_by_salt[s] for k in keys_all))
    checks["fast_auroc_vs_sklearn"] = fast_check
    checks["bootstrap_drop_counts"] = est["checks"][
        "bootstrap_drop_counts"]
    if expected is not None:
        eq = est["checks"]["fix5a_equality"]
        checks["fix5a_equality"] = eq
        checks["fix5a_equality_all_pass"] = bool(all(
            v["pass_1e_9"] for cell in A.CELLS for v in eq[cell].values()))
    else:
        checks["fix5a_equality_all_pass"] = None
    if not checks["arm_s_mask_checks_all_pass"]:
        raise E.EvalError("arm_s_mask_checks_failed", {})
    if expected is not None and not checks["fix5a_equality_all_pass"]:
        raise E.EvalError("fix5a_equality_check_failed", {})

    # ---------------- write compact per-draw label-free score file --------
    scores_path = out_dir / "fix6a_scores.npz"
    tmp = str(scores_path) + ".tmp.npz"
    cells_arr = np.asarray(A.CELLS, dtype=str)
    scores_S_all = np.stack([np.stack(
        [per_partition[s]["scores_S"][cell] for s in A.P0_SALTS])
        for cell in A.CELLS])  # (6, 10, n_draws, 1373)
    scores_A_all = np.stack([np.stack(
        [per_partition[s]["scores_A"][cell] for s in A.P0_SALTS])
        for cell in A.CELLS])
    scores_C_all = np.stack([np.stack(
        [per_partition[s]["scores_C"][cell] for s in A.P0_SALTS])
        for cell in A.CELLS])
    all_draw_seeds = np.array(
        [[[A.draw_seed(s, f, d) for d in range(n_draws)]
          for f in range(int(E.N_FOLDS))] for s in A.P0_SALTS],
        dtype=np.int64)
    np.savez_compressed(
        tmp,
        header=np.array(HEADER), task=np.array(TASK_ID),
        patient_ids=np.asarray(canon, dtype=str),
        cells=cells_arr,
        partitions=np.asarray(A.P0_SALTS, dtype=str),
        scores_S=scores_S_all, scores_A=scores_A_all,
        scores_C=scores_C_all, draw_seeds=all_draw_seeds,
        n_draws=np.array(int(n_draws)))
    os.replace(tmp, str(scores_path))
    scores_info = {"file": scores_path.name,
                   "bytes": int(scores_path.stat().st_size),
                   "sha256": A.sha256_file(scores_path),
                   "shape_scores_S": list(scores_S_all.shape),
                   "shape_scores_A": list(scores_A_all.shape),
                   "shape_scores_C": list(scores_C_all.shape),
                   "n_draws": int(n_draws)}

    # ---------------- results document ----------------
    results = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "created_utc": _utc(),
        "synthetic": bool(synthetic),
        "protocol_sha256": embed.get("protocol_sha256"),
        "freeze_sha256": embed.get("freeze_sha256"),
        "cohort": cohort,
        "draws": {
            "n_draws": int(n_draws), "n_draws_planned": int(n_draws_planned),
            "reduced": bool(gate["reduced"]),
            "t_partition_01_s": float(gate["t_partition_01_s"]),
            "estimated_full_run_s": float(gate["estimated_full_run_s"]),
            "rule": gate["rule"],
            "auroc_computed_before_decision": False,
            "seed_rule": ("draw seed = int(first 8 hex of "
                          "sha256('p0-fix6a|<partition>|<fold>|<draw>'), 16); "
                          "fold 0..4; draw 0..n_draws-1"),
        },
        "sampler": {
            "definition": (
                "For partition salt and outer fold f: candidates = all "
                "negative patients (patient label 0) whose fold != f, sorted "
                "ascending as strings; k = number of biopsied-negative "
                "patients with fold != f; draw d selects k candidates without "
                "replacement by partial Fisher-Yates: rng = "
                "numpy.random.default_rng(seed); for i=0..k-1, j = "
                "rng.integers(i, len(candidates)); swap entries i and j; the "
                "first k entries are the drawn negative patients. Same drawn "
                "patients for every encoder and pooling."),
            "arm_s_rows": (
                "Arm C's exact training rows for fold f (biopsied images of "
                "biopsied patients with fold != f), minus the rows of "
                "biopsied-negative patients (patient label 0, any biopsied "
                "image), plus ALL images of each drawn negative patient; "
                "positive patients' rows stay exactly as in Arm C."),
            "n_draws_per_partition": int(n_draws),
            "folds": [int(f) for f in range(int(E.N_FOLDS))],
        },
        "item2_estimates": {
            "cells": est["cells"],
            "points": est["points"],
            "estimand_definitions": est["estimand_definitions"],
            "cohort": est["cohort"],
        },
        "training_counts": training_counts,
        "checks": checks,
        "bootstrap_draw_spec": est["bootstrap_draw_spec"],
        "timing": {
            "workers": int(workers),
            "boot_elapsed_s": float(boot_elapsed),
            "partition_elapsed_s": {s: float(elapsed_by_salt[s])
                                    for s in A.P0_SALTS},
            "total_elapsed_before_verify_s": float(time.time() - t_start),
        },
        "source_files": {
            "source_of_estimates": "out/fix6a_scores.npz (label-free patient "
                                   "scores; labels joined on the VM only)",
            "scores_npz": scores_info,
            "fix1_score_files": {
                cid: {"sha256": fix1_scores[cid]["sha256"],
                      "bytes": fix1_scores[cid]["bytes"]}
                for cid in sorted(fix1_scores)} if not synthetic else {},
            "feature_pins": feature_info if not synthetic else {},
            "metadata": meta_info if not synthetic else {},
        },
        "gate": gate,
    }
    agg = E.assert_aggregate_only(results)
    if agg:
        raise E.EvalError("results_not_aggregate_only",
                          {"problems": agg[:5]})
    results_path = out_dir / "fix6a_results.json"
    results_sha = A.write_json_atomic(results_path, results)

    # ---------------- full-precision VM verification from written files ----
    emit("verify_start")
    t_ver = time.time()
    v = verify_all(out_dir, work_dir, embed, labels_full, biopsied_pat,
                   canon, records, n_draws, n_boot, seed, alpha, workers,
                   synthetic, expected)
    mand = dict(v["mandatory_checks"])
    mand["fast_auroc_vs_sklearn_pass"] = bool(fast_check["pass_1e_9"])
    verify_doc = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "created_utc": _utc(),
        "source_file": {"file": "out/fix6a_scores.npz",
                        "sha256": scores_info["sha256"],
                        "bytes": scores_info["bytes"]},
        "results_file": {"file": "out/fix6a_results.json",
                         "sha256": results_sha},
        "verify_elapsed_s": float(time.time() - t_ver),
        "fast_auroc_vs_sklearn": fast_check,
        "sections": v["sections"],
        "n_numeric_leaves": int(v["n_numeric_leaves"]),
        "n_mismatches": int(len(v["mismatches"])),
        "mismatches": v["mismatches"][:20],
        "max_abs_diff": float(v["max_abs_diff"]),
        "full_precision_all_equal": bool(len(v["mismatches"]) == 0),
        "mandatory_checks": mand,
        "all_mandatory_checks_pass": bool(all(
            bool(x) for x in mand.values())),
    }
    verify_sha = A.write_json_atomic(out_dir / "fix6a_verify.json",
                                     verify_doc)
    emit("verify_done", n_mismatches=int(len(v["mismatches"])),
         full_precision_all_equal=bool(len(v["mismatches"]) == 0))

    # ---------------- tables ----------------
    tables_md = A.render_tables_md(results, "out/fix6a_results.json",
                                   results_sha)
    tables_path = out_dir / "fix6a_tables.md"
    tables_sha = _write_text(tables_path, tables_md)

    # ---------------- manifest ----------------
    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.name == "fix6a_manifest.json":
            continue
        files[p.name] = {"bytes": int(p.stat().st_size),
                         "sha256": A.sha256_file(p)}
    manifest = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "created_utc": _utc(),
        "kernel_slug": embed.get("kernel_slug"),
        "total_bytes": int(sum(v_["bytes"] for v_ in files.values())),
        "files": files,
        "results_sha256": results_sha,
        "verify_sha256": verify_sha,
        "tables_sha256": tables_sha,
        "scores_sha256": scores_info["sha256"],
        "n_draws": int(n_draws),
        "total_elapsed_s": float(time.time() - t_start),
    }
    A.write_json_atomic(out_dir / "fix6a_manifest.json", manifest)
    emit("kernel_done", total_elapsed_s=float(time.time() - t_start),
         n_draws=int(n_draws), results_sha256=results_sha)
    return 0


def _fast_auroc_smoke(per_partition, canon, labels_full, biopsied_pat, n_boot,
                      seed, n_draws):
    """Exactness check of the vectorised bootstrap AUROC vs sklearn on 3 draws."""
    from sklearn.metrics import roc_auc_score
    B = min(3, int(n_boot))
    counts = A.bootstrap_counts(len(canon), n_boot=B, seed=seed)
    counts_full = A.bootstrap_counts(len(canon), n_boot=int(n_boot),
                                     seed=seed)
    counts_T = np.ascontiguousarray(counts_full[:B].T)
    pos_idx = np.flatnonzero(labels_full == 1)
    neg_all = np.flatnonzero(labels_full == 0)
    ret_idx = np.flatnonzero((labels_full == 0) & biopsied_pat)
    rem_idx = np.flatnonzero((labels_full == 0) & (~biopsied_pat))
    max_diff = 0.0
    n_cmp = 0
    max_diff_note = None
    salt = A.P0_SALTS[0]
    cell = A.CELLS[0]
    for arm in ("A", "C", "S"):
        if arm == "S":
            vecs = [per_partition[salt]["scores_S"][cell][0]]
        else:
            vecs = [per_partition[salt]["scores_%s" % arm][cell]]
        for s_vec in vecs:
            fast = A.boot_auc_all_subsets(counts_T, s_vec, pos_idx, neg_all,
                                          ret_idx, rem_idx)
            for b in range(B):
                w = counts[b]
                idx = np.repeat(np.arange(len(canon)), w.astype(int))
                yy = labels_full[idx]
                ss = np.asarray(s_vec)[idx]
                ref = {
                    "all_neg": float(roc_auc_score(yy, ss)),
                    "retained_neg": float(roc_auc_score(
                        yy[biopsied_pat[idx]], ss[biopsied_pat[idx]])),
                    "removed_neg": float(roc_auc_score(
                        np.concatenate([yy[yy == 1],
                                        yy[(~biopsied_pat[idx]) & (yy == 0)]]),
                        np.concatenate([ss[yy == 1],
                                        ss[(~biopsied_pat[idx])
                                           & (yy == 0)]]))),
                }
                for name in ref:
                    d = abs(float(fast[name][b]) - float(ref[name]))
                    n_cmp += 1
                    if d > max_diff:
                        max_diff = d
                        max_diff_note = {"arm": arm, "subset": name, "draw": b}
    if max_diff > 1e-9:
        raise E.EvalError("fast_auroc_mismatch_vs_sklearn",
                          {"max_abs_diff": float(max_diff)})
    return {"max_abs_diff_vs_sklearn": float(max_diff),
            "n_comparisons": int(n_cmp),
            "worst": max_diff_note,
            "draws_checked": int(B),
            "pass_1e_9": bool(max_diff <= 1e-9)}


def verify_all(out_dir, work_dir, embed, labels_full, biopsied_pat, canon,
               records, n_draws, n_boot, seed, alpha, workers, synthetic,
               expected):
    """Recompute every numeric leaf of the results from the written score file."""
    out_dir = Path(out_dir)
    res_path = out_dir / "fix6a_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    with np.load(str(out_dir / "fix6a_scores.npz"),
                 allow_pickle=False) as z:
        pids = [str(x) for x in z["patient_ids"].tolist()]
        cells = [str(x) for x in z["cells"].tolist()]
        salts = [str(x) for x in z["partitions"].tolist()]
        scores_S = np.asarray(z["scores_S"], dtype=np.float64)
        scores_A = np.asarray(z["scores_A"], dtype=np.float64)
        scores_C = np.asarray(z["scores_C"], dtype=np.float64)
        zd = int(np.asarray(z["n_draws"]).ravel()[0])
    if pids != list(canon) or cells != list(A.CELLS) \
            or salts != list(A.P0_SALTS) or zd != int(n_draws):
        raise E.EvalError("verify_scores_npz_schema_mismatch", {})
    per_partition = {}
    for si, salt in enumerate(A.P0_SALTS):
        per_partition[salt] = {
            "pids": list(canon), "labels": labels_full.copy(),
            "biopsied": biopsied_pat.copy(),
            "scores_A": {cell: scores_A[ci, si] for ci, cell in
                         enumerate(A.CELLS)},
            "scores_C": {cell: scores_C[ci, si] for ci, cell in
                         enumerate(A.CELLS)},
            "scores_S": {cell: scores_S[ci, si] for ci, cell in
                         enumerate(A.CELLS)},
        }
    recomp = A.assemble_estimates(
        per_partition, n_draws=n_draws, n_boot=n_boot, seed=seed,
        alpha=alpha, enforce_counts=not synthetic, expected=expected,
        workers=workers)
    plans = {salt: A.build_partition_plan(records, salt, n_draws)
             for salt in A.P0_SALTS}
    tc = A.summarize_training_counts(plans)
    tc["by_fold"] = {
        salt: {str(f): {"A": plans[salt]["folds"][f]["counts_A"],
                        "C": plans[salt]["folds"][f]["counts_C"],
                        "S_mean_over_draws":
                            plans[salt]["folds"][f]["counts_S_mean"]}
               for f in sorted(plans[salt]["folds"])}
        for salt in A.P0_SALTS}

    acc = {"n_numeric": 0, "n_compared": 0, "mismatches": [],
           "max_abs_diff": 0.0, "n_none": 0}
    sections = {}
    a = A.compare_numeric_leaves(
        {"item2_estimates": results["item2_estimates"]},
        {"item2_estimates": {"cells": recomp["cells"],
                             "points": recomp["points"],
                             "estimand_definitions":
                                 recomp["estimand_definitions"],
                             "cohort": recomp["cohort"]}},
        path="results", acc=acc, tol=0.0)
    A.compare_numeric_leaves(
        {"training_counts": results["training_counts"]},
        {"training_counts": tc}, path="results", acc=a, tol=0.0)
    r_checks = {"bootstrap_drop_counts":
                results["checks"]["bootstrap_drop_counts"],
                "fix5a_equality_all_pass":
                results["checks"]["fix5a_equality_all_pass"]}
    c_checks = {"bootstrap_drop_counts":
                recomp["checks"]["bootstrap_drop_counts"],
                "fix5a_equality_all_pass": (None if expected is None else
                                            bool(all(
                                                v["pass_1e_9"]
                                                for cell in A.CELLS
                                                for v in recomp["checks"]
                                                ["fix5a_equality"]
                                                [cell].values())))}
    if "fix5a_equality" in results["checks"]:
        r_checks["fix5a_equality"] = results["checks"]["fix5a_equality"]
        c_checks["fix5a_equality"] = recomp["checks"].get("fix5a_equality")
    A.compare_numeric_leaves(r_checks, c_checks, path="results.checks",
                             acc=a, tol=0.0)
    sections["item2_estimates_training_counts_checks"] = {
        "n_numeric": int(a["n_numeric"]), "n_mismatches":
            int(len(a["mismatches"]))}
    mand = {
        "full_precision_all_equal": bool(len(a["mismatches"]) == 0),
        "n_mismatches_zero": bool(len(a["mismatches"]) == 0),
        "max_abs_diff_zero": bool(float(a["max_abs_diff"]) == 0.0),
    }
    return {
        "sections": sections, "n_numeric_leaves": int(a["n_numeric"]),
        "mismatches": a["mismatches"], "max_abs_diff": float(a["max_abs_diff"]),
        "mandatory_checks": mand,
    }
