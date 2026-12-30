#!/usr/bin/env python3
"""r1b_engine.py -- one (encoder, partition) shard for p0-r1b.

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Fits Arms A, B, C (Cbio and all-image C), S and S-img for one encoder and one
partition.  Fits are shared across max and mean pooling (the penalty is
selected inside each pooling from the same fitted probabilities), inner folds
are cached per (arm, fold, draw), and independent fits are executed through
the batch solver (float64 batched L-BFGS on GPU when requested, scipy P1
reference solver otherwise).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

import rob_engine as E
import r1b_core as C
from r1b_solver import BatchSolver

POOLINGS = C.POOLINGS
LAMBDA_GRID = C.LAMBDA_GRID
INNER_SEED = C.INNER_SEED
INNER_FOLDS = C.INNER_FOLDS


def canonical_encoder(name):
    s = str(name).lower()
    if s in ("dinov2", "dinov2ref", "dinov2_ref"):
        return "dinov2"
    if s == "clip":
        return "clip"
    if s == "convnext":
        return "convnext"
    raise E.EvalError("encoder_unknown", {"encoder": str(name)})


def _inner_folds_for_rows(cohort, train_rows):
    pids_img = cohort["image_pids"]
    labels_img = cohort["image_label"]
    pids_tr = [pids_img[int(r)] for r in train_rows]
    y_tr = labels_img[train_rows]
    plabel = {}
    for p, y in zip(pids_tr, y_tr):
        plabel[p] = max(plabel.get(p, 0), int(y))
    uniq = sorted(plabel)
    if len(uniq) < 2:
        raise E.EvalError("too_few_patients_inner", {"n": len(uniq)})
    n_pos = int(sum(1 for v in plabel.values() if v == 1))
    n_neg = int(len(uniq) - n_pos)
    if n_pos and n_neg:
        k = min(int(INNER_FOLDS), n_pos, n_neg)
    else:
        k = min(int(INNER_FOLDS), len(uniq))
    k = max(2, min(int(k), len(uniq)))
    inner = E.assign_inner_folds(pids_tr, [plabel[p] for p in pids_tr],
                                 n_folds=k, seed=int(INNER_SEED))
    return inner, pids_tr, int(k)


def fit_loop(cohort, solver, train_rows, eval_rows, fold,
             poolings=POOLINGS, want_inner_oof=False):
    """Inner-CV lambda selection shared across poolings + outer fit.

    Mirrors rob_engine._prepare_inner_structure / inner_cv_auroc_and_probs /
    run_outer_loops exactly for lambda selection and outer predictions, but
    fits each penalty once and reuses the probabilities for both poolings.
    """
    train_rows = np.asarray(train_rows, dtype=np.int64)
    eval_rows = np.asarray(eval_rows, dtype=np.int64)
    y_img = cohort["image_label"]
    img_pat_idx = cohort["img_pat_idx"]
    if train_rows.size == 0 or eval_rows.size == 0:
        raise E.EvalError("empty_loop_rows", {"fold": int(fold)})
    if np.any(cohort["_folds_img"][train_rows] == int(fold)):
        raise E.EvalError("test_patient_in_training", {"fold": int(fold)})
    inner, pids_tr, k_inner = _inner_folds_for_rows(cohort, train_rows)
    fmap = np.array([inner[cohort["image_pids"][int(r)]]
                     for r in train_rows], dtype=np.int64)
    L = len(LAMBDA_GRID)
    fold_aurocs = {pl: [[] for _ in range(L)] for pl in poolings}
    val_records = []
    for j in sorted(set(fmap.tolist())):
        va_mask = fmap == j
        tr_mask = ~va_mask
        gtr_rows = train_rows[np.flatnonzero(tr_mask)]
        gva_rows = train_rows[np.flatnonzero(va_mask)]
        fit = solver.fit(gtr_rows, y_img[gtr_rows], LAMBDA_GRID)
        probs = solver.predict(fit, gva_rows)  # (n_va, L)
        if probs.ndim == 1:
            probs = probs[:, None]
        val_records.append((np.flatnonzero(va_mask), probs))
        if len(set(int(v) for v in y_img[gtr_rows])) < 2:
            continue
        va_pat_global = img_pat_idx[gva_rows]
        present, yl_f = C.group_stats(y_img[gva_rows].astype(np.float64),
                                      va_pat_global, "max")
        yl = yl_f.astype(np.int64)
        for pl in poolings:
            _, agg = C.group_stats(probs, va_pat_global, pl)
            for li in range(L):
                fold_aurocs[pl][li].append(E.auroc(yl, agg[:, li]))
    per_pl = {}
    for pl in poolings:
        scores = []
        for li in range(L):
            vals = fold_aurocs[pl][li]
            if not vals:
                raise E.EvalError("inner_cv_no_valid_fold", {
                    "fold": int(fold), "lambda": float(LAMBDA_GRID[li])})
            scores.append(float(np.mean(vals)))
        entry = E.select_lambda_from_scores(
            scores, int(fold), LAMBDA_GRID,
            n_train_images=int(train_rows.size),
            n_val_images=int(eval_rows.size))
        li = int(entry["lambda_index"])
        oof = None
        if want_inner_oof:
            oof = np.full(train_rows.size, np.nan, dtype=np.float64)
            for va_local, probs in val_records:
                oof[va_local] = probs[:, li]
            if not np.all(np.isfinite(oof)):
                raise E.EvalError("inner_oof_non_finite", {"fold": int(fold)})
        per_pl[pl] = {
            "lambda": float(entry["lambda"]),
            "lambda_index": li,
            "edge": bool(entry["edge"]),
            "inner_auroc": float(entry["inner_auroc"]),
            "inner_scores": [float(x) for x in scores],
            "inner_oof": oof,
            "k_inner": int(k_inner),
            "n_train_rows": int(train_rows.size),
            "n_eval_rows": int(eval_rows.size),
        }
    unique_lams = sorted(set(float(per_pl[pl]["lambda"]) for pl in poolings))
    fit = solver.fit(train_rows, y_img[train_rows], unique_lams)
    probs_eval = solver.predict(fit, eval_rows)
    if probs_eval.ndim == 1:
        probs_eval = probs_eval[:, None]
    for pl in poolings:
        ui = unique_lams.index(float(per_pl[pl]["lambda"]))
        per_pl[pl]["prob_eval"] = probs_eval[:, ui].copy()
    return per_pl


def _assign_patient_scores(n_pat, present_idx, scores):
    out = np.full(n_pat, np.nan, dtype=np.float64)
    out[np.asarray(present_idx, dtype=np.int64)] = np.asarray(
        scores, dtype=np.float64)
    return out


def _patient_scores_from_rows(cohort, prob_vec, rows, pooling):
    rows = np.asarray(rows, dtype=np.int64)
    pat = cohort["img_pat_idx"][rows]
    present, sc = C.group_stats(np.asarray(prob_vec, dtype=np.float64)[rows],
                                pat, pooling)
    return _assign_patient_scores(cohort["n_patients"], present, sc)


def _progress_init(cells, n_pat, n_draws):
    return {
        "scores_A": np.full((len(cells), n_pat), np.nan, dtype=np.float64),
        "scores_C": np.full((len(cells), n_pat), np.nan, dtype=np.float64),
        "scores_B": np.full((len(cells), n_pat), np.nan, dtype=np.float64),
        "scores_Cbio": np.full((len(cells), n_pat), np.nan, dtype=np.float64),
        "scores_S": np.full((len(cells), int(n_draws), n_pat), np.nan,
                            dtype=np.float64),
        "scores_Simg": np.full((len(cells), int(n_draws), n_pat), np.nan,
                               dtype=np.float64),
        "fold_thresholds_A": np.full((len(cells), C.N_FOLDS), np.nan,
                                     dtype=np.float64),
        "completed": set(),
        "lambda_info": {},
    }


def _progress_save(path, cohort, enc, partition, cells, n_draws, prog):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(
        tmp,
        patient_ids=np.asarray(cohort["patient_ids"], dtype=str),
        encoder=np.array(str(enc)), partition=np.array(str(partition)),
        cells=np.asarray(cells, dtype=str), n_draws=np.array(int(n_draws)),
        scores_A=prog["scores_A"], scores_C=prog["scores_C"],
        scores_B=prog["scores_B"], scores_Cbio=prog["scores_Cbio"],
        scores_S=prog["scores_S"], scores_Simg=prog["scores_Simg"],
        fold_thresholds_A=prog["fold_thresholds_A"],
        completed=np.array(json.dumps(sorted(prog["completed"]))),
        lambda_info=np.array(json.dumps(prog["lambda_info"],
                                        sort_keys=True)),
    )
    os.replace(tmp, str(path))


def _progress_load(path, cohort, enc, partition, cells, n_draws, prog):
    with np.load(str(path), allow_pickle=False) as z:
        pids = [str(x) for x in z["patient_ids"].tolist()]
        if pids != list(cohort["patient_ids"]):
            raise E.EvalError("progress_patient_ids_mismatch", {})
        if str(z["encoder"].item()) != str(enc) or \
                str(z["partition"].item()) != str(partition):
            raise E.EvalError("progress_identity_mismatch", {})
        if [str(x) for x in z["cells"].tolist()] != list(cells):
            raise E.EvalError("progress_cells_mismatch", {})
        if int(z["n_draws"]) != int(n_draws):
            raise E.EvalError("progress_n_draws_mismatch", {})
        for key in ("scores_A", "scores_C", "scores_B", "scores_Cbio"):
            if np.asarray(z[key]).shape != prog[key].shape:
                raise E.EvalError("progress_shape_mismatch", {"key": key})
            prog[key] = np.asarray(z[key], dtype=np.float64).copy()
        for key in ("scores_S", "scores_Simg"):
            if np.asarray(z[key]).shape != prog[key].shape:
                raise E.EvalError("progress_shape_mismatch", {"key": key})
            prog[key] = np.asarray(z[key], dtype=np.float64).copy()
        prog["fold_thresholds_A"] = np.asarray(
            z["fold_thresholds_A"], dtype=np.float64).copy()
        prog["completed"] = set(json.loads(str(z["completed"].item())))
        prog["lambda_info"] = json.loads(str(z["lambda_info"].item()))
    return prog


def run_partition_shard(cohort, X, encoder, partition, *,
                        solver_mode="scipy", device="auto",
                        solver_opts=None, n_draws=C.N_DRAWS_PLANNED,
                        poolings=POOLINGS, include_s=True,
                        allowed_partitions=None,
                        checkpoint_path=None,
                        progress=None, t0=None):
    """Compute label-free patient scores for one (encoder, partition).

    Tasks are independent outer folds/draws; with `checkpoint_path` the
    partial arrays and completed task keys are saved atomically after each
    task and reloaded on restart, so a kill loses at most one task and the
    resumed arrays are identical to an uninterrupted run.
    """
    import json as _json
    import os as _os
    t_start = time.time() if t0 is None else float(t0)
    enc = canonical_encoder(encoder)
    allowed = tuple(C.PARTITIONS if allowed_partitions is None
                    else allowed_partitions)
    if str(partition) not in allowed:
        raise E.EvalError("partition_invalid", {"partition": str(partition)})
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != cohort["n_images"]:
        raise E.EvalError("features_shape", {
            "shape": list(X.shape), "n_images": cohort["n_images"]})
    if not np.all(np.isfinite(X)):
        raise E.EvalError("features_non_finite", {})
    poolings = tuple(poolings)
    if any(p not in C.POOLINGS for p in poolings):
        raise E.EvalError("pooling_invalid", {"poolings": list(poolings)})
    cells = [enc + "__" + p for p in poolings]
    n_pat = cohort["n_patients"]
    n_img = cohort["n_images"]
    plan = C.build_partition_plan(cohort, partition, n_draws)
    mask_checks = C.check_plan_masks(cohort, partition, plan)
    if not all(v["all_pass"] for v in mask_checks.values()):
        failed = {f: [k for k, ok in v.items()
                      if k != "per_draw" and ok is not True]
                  for f, v in mask_checks.items()}
        raise E.EvalError("mask_checks_failed", {"failed": failed})
    pf = C.patient_folds(cohort, partition)
    folds_img = pf[cohort["img_pat_idx"]]
    cohort2 = dict(cohort)
    cohort2["_folds_img"] = folds_img
    labels_img = cohort["image_label"]
    bio_img = cohort["image_biopsied"]
    img_pat_idx = cohort["img_pat_idx"]
    n_draws_int = int(n_draws)
    solver = BatchSolver(X, mode=solver_mode, device=device,
                         **(solver_opts or {}))
    prog = _progress_init(cells, n_pat, n_draws_int)
    resumed_skipped = 0
    resumed_tasks = []
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        prog = _progress_load(checkpoint_path, cohort, enc, partition, cells,
                              n_draws_int, prog)
        resumed_tasks = sorted(prog["completed"])
        resumed_skipped = len(resumed_tasks)

    def emit(ev, **kw):
        if progress is not None:
            try:
                progress(ev, **kw)
            except Exception:  # noqa: BLE001
                pass

    emit("partition_start", encoder=enc, partition=str(partition),
         n_images=int(n_img), n_patients=int(n_pat),
         n_draws=n_draws_int, solver=str(solver_mode),
         resumed_tasks=resumed_skipped,
         checkpoint_path=(str(checkpoint_path)
                          if checkpoint_path is not None else None))

    def checkpoint(task_key):
        prog["completed"].add(task_key)
        if checkpoint_path is not None:
            _progress_save(checkpoint_path, cohort, enc, partition, cells,
                           n_draws_int, prog)

    # ---------------- Arm A + B tasks (one per outer fold) ----------------
    t_armA = time.time()
    for f in range(C.N_FOLDS):
        key = "A|%d" % f
        if key in prog["completed"]:
            continue
        train_rows = np.flatnonzero(folds_img != f)
        eval_rows = np.flatnonzero(folds_img == f)
        per_pl = fit_loop(cohort2, solver, train_rows, eval_rows, f,
                          poolings=poolings, want_inner_oof=True)
        bio_sel = bio_img[eval_rows] == 1
        for ci, (pl, cell) in enumerate(zip(poolings, cells)):
            probs = np.asarray(per_pl[pl]["prob_eval"], dtype=np.float64)
            present, sc = C.group_stats(probs, img_pat_idx[eval_rows], pl)
            prog["scores_A"][ci, present] = sc
            if np.any(bio_sel):
                p2, sc2 = C.group_stats(probs[bio_sel],
                                        img_pat_idx[eval_rows[bio_sel]], pl)
                prog["scores_B"][ci, p2] = sc2
            rec = per_pl[pl]["inner_oof"]
            rows = train_rows
            present_t, sc_t = C.group_stats(rec, img_pat_idx[rows], pl)
            _, yl_t = C.group_stats(labels_img[rows].astype(np.float64),
                                    img_pat_idx[rows], "max")
            neg = sc_t[yl_t.astype(np.int64) == 0]
            if neg.size == 0:
                raise E.EvalError("no_negative_training_patients",
                                  {"arm": "A", "fold": int(f)})
            prog["fold_thresholds_A"][ci, f] = float(
                E.percentile_threshold(neg, C.TARGET_SPECIFICITY))
            prog["lambda_info"].setdefault("A", {}).setdefault(
                str(f), {})[pl] = {
                    "lambda": per_pl[pl]["lambda"],
                    "lambda_index": per_pl[pl]["lambda_index"],
                    "edge": per_pl[pl]["edge"],
                    "inner_auroc": per_pl[pl]["inner_auroc"],
                    "k_inner": per_pl[pl]["k_inner"],
                }
        checkpoint(key)
        emit("task_done", task=key, elapsed_total=round(
            float(time.time() - t_start), 3))
    timings = {"A": round(float(time.time() - t_armA), 3)}

    # ---------------- Arm C tasks (one per outer fold) ----------------
    t_armC = time.time()
    for f in range(C.N_FOLDS):
        key = "C|%d" % f
        if key in prog["completed"]:
            continue
        train_rows = np.flatnonzero((bio_img == 1) & (folds_img != f))
        eval_rows = np.flatnonzero(folds_img == f)
        per_pl = fit_loop(cohort2, solver, train_rows, eval_rows, f,
                          poolings=poolings, want_inner_oof=False)
        bio_sel = bio_img[eval_rows] == 1
        for ci, (pl, cell) in enumerate(zip(poolings, cells)):
            probs = np.asarray(per_pl[pl]["prob_eval"], dtype=np.float64)
            present, sc = C.group_stats(probs, img_pat_idx[eval_rows], pl)
            prog["scores_C"][ci, present] = sc
            if np.any(bio_sel):
                p2, sc2 = C.group_stats(probs[bio_sel],
                                        img_pat_idx[eval_rows[bio_sel]], pl)
                prog["scores_Cbio"][ci, p2] = sc2
            prog["lambda_info"].setdefault("C", {}).setdefault(
                str(f), {})[pl] = {
                    "lambda": per_pl[pl]["lambda"],
                    "lambda_index": per_pl[pl]["lambda_index"],
                    "edge": per_pl[pl]["edge"],
                    "inner_auroc": per_pl[pl]["inner_auroc"],
                    "k_inner": per_pl[pl]["k_inner"],
                }
        checkpoint(key)
        emit("task_done", task=key, elapsed_total=round(
            float(time.time() - t_start), 3))
    timings["C"] = round(float(time.time() - t_armC), 3)

    # ---------------- Arm S / S-img tasks (draw x outer fold) ------------
    if include_s:
        for arm, mask_key in (("S", "s_masks"), ("Simg", "simg_masks")):
            t_arm = time.time()
            for d in range(n_draws_int):
                for f in range(C.N_FOLDS):
                    key = "%s|%d|%d" % (arm, d, f)
                    if key in prog["completed"]:
                        continue
                    mask = plan["folds"][f][mask_key][d]
                    train_rows = np.flatnonzero(mask)
                    eval_rows = np.flatnonzero(folds_img == f)
                    per_pl = fit_loop(cohort2, solver, train_rows,
                                      eval_rows, f, poolings=poolings,
                                      want_inner_oof=False)
                    dest = prog["scores_S"] if arm == "S" else \
                        prog["scores_Simg"]
                    for ci, (pl, cell) in enumerate(zip(poolings, cells)):
                        probs = np.asarray(per_pl[pl]["prob_eval"],
                                           dtype=np.float64)
                        present, sc = C.group_stats(
                            probs, img_pat_idx[eval_rows], pl)
                        dest[ci, d, present] = sc
                        prog["lambda_info"].setdefault(arm, {}).setdefault(
                            str(d), {}).setdefault(str(f), {})[pl] = {
                                "lambda": per_pl[pl]["lambda"],
                                "lambda_index": per_pl[pl]["lambda_index"],
                                "edge": per_pl[pl]["edge"],
                                "inner_auroc": per_pl[pl]["inner_auroc"],
                                "k_inner": per_pl[pl]["k_inner"],
                            }
                    checkpoint(key)
                    emit("task_done", task=key, elapsed_total=round(
                        float(time.time() - t_start), 3))
            timings[arm] = round(float(time.time() - t_arm), 3)

    # ---------------- final validation ----------------
    for ci, cell in enumerate(cells):
        if not np.all(np.isfinite(prog["scores_A"][ci])):
            raise E.EvalError("arm_A_scores_incomplete", {"cell": cell})
        if not np.all(np.isfinite(prog["scores_C"][ci])):
            raise E.EvalError("arm_C_scores_incomplete", {"cell": cell})
        if not np.all(np.isfinite(prog["fold_thresholds_A"][ci])):
            raise E.EvalError("thresholds_incomplete", {"cell": cell})
        bio_pat = cohort["patient_biopsied"].astype(bool)
        for arr_name in ("scores_B", "scores_Cbio"):
            arr = prog[arr_name][ci]
            if not np.all(np.isfinite(arr[bio_pat])) or \
                    np.any(np.isfinite(arr[~bio_pat])):
                raise E.EvalError("biopsied_scores_pattern",
                                  {"cell": cell, "array": arr_name})
        if include_s:
            if not np.all(np.isfinite(prog["scores_S"][ci])):
                raise E.EvalError("arm_S_scores_incomplete", {"cell": cell})
            if not np.all(np.isfinite(prog["scores_Simg"][ci])):
                raise E.EvalError("arm_Simg_scores_incomplete",
                                  {"cell": cell})
    mem = {}
    try:
        import resource
        mem["peak_rss_kb"] = int(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        if torch.cuda.is_available():
            mem["gpu_peak_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated())
            mem["gpu_peak_reserved_bytes"] = int(
                torch.cuda.max_memory_reserved())
            mem["gpu_device"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass

    out = {
        "encoder": enc,
        "partition": str(partition),
        "cells": cells,
        "patient_ids": list(cohort["patient_ids"]),
        "scores_A": prog["scores_A"],
        "scores_C": prog["scores_C"],
        "scores_B": prog["scores_B"],
        "scores_Cbio": prog["scores_Cbio"],
        "scores_S": prog["scores_S"],
        "scores_Simg": prog["scores_Simg"],
        "fold_thresholds_A": prog["fold_thresholds_A"],
        "mask_checks": mask_checks,
        "lambda_info": prog["lambda_info"],
        "timings": timings,
        "elapsed_s": round(float(time.time() - t_start), 3),
        "solver_mode": str(solver_mode),
        "memory": mem,
        "resume": {
            "resumed": bool(resumed_skipped > 0),
            "n_tasks_skipped": int(resumed_skipped),
            "n_tasks_total": int(len(prog["completed"])),
        },
    }
    return out


def scores_for_gap_check(cohort, shard):
    """Point gaps for the primary cell from a shard (A and C only)."""
    cell = C.PRIMARY_CELL
    cells = list(shard["cells"])
    if cell not in cells:
        raise E.EvalError("primary_cell_missing", {"cells": cells})
    ci = cells.index(cell)
    labels = cohort["patient_label"]
    biopsied = cohort["patient_biopsied"].astype(bool)
    pos_idx = np.flatnonzero(labels == 1)
    ret_idx = np.flatnonzero((labels == 0) & biopsied)
    rem_idx = np.flatnonzero((labels == 0) & (~biopsied))
    sA = np.asarray(shard["scores_A"][ci], dtype=np.float64)
    sC = np.asarray(shard["scores_C"][ci], dtype=np.float64)
    out = {}
    for arm, s in (("A", sA), ("C", sC)):
        a_all = float(E.auroc(labels, s))
        a_ret = float(E._binary_contrast_auc(s[pos_idx], s[ret_idx]))
        a_rem = float(E._binary_contrast_auc(s[pos_idx], s[rem_idx]))
        out["auc_all_" + arm] = a_all
        out["auc_retained_" + arm] = a_ret
        out["auc_removed_" + arm] = a_rem
        out["gap_" + arm] = float(a_all - a_ret)
    return out
