#!/usr/bin/env python3
"""r1b_kernel.py -- Kaggle/Vm entry points for p0-r1b.

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Modes (chosen by embed["mode"]):
  * pad_repro : stage-1 PAD-UFES-20 Arms A and C reproduction check (CPU);
  * agreement : stage-1 float64 GPU solver agreement check (synthetic + one
                real PAD training fold; never prints AUROC values);
  * shards    : stage-2 shard (encoder x partition) run on the p0-r1a dataset;
  * merge     : stage-2 merge of all shards into r1_results.json / r1_scores.npz.
No dataset rows are ever written to disk by these modes except label-free
patient scores and aggregate outputs; the Mac receives only aggregate files
and label-free scores.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import rob_engine as E
import r1b_core as C
import r1b_engine as G
from r1b_solver import BatchSolver, solver_agreement_synthetic_and_real

TASK_ID = C.TASK_ID
HEADER = C.HEADER
STAMP = C.STAMP
BANNER = C.BANNER
PAD_PARTITIONS = tuple("p0-split-%02d" % i for i in range(1, 11))


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _paths(embed):
    work = Path(os.environ.get("R1B_WORK_DIR",
                               str(embed.get("work_dir", "/kaggle/working"))))
    inp = Path(os.environ.get("R1B_INPUT_ROOT",
                              str(embed.get("input_root", "/kaggle/input"))))
    out = work / str(embed.get("out_subdir", "out"))
    out.mkdir(parents=True, exist_ok=True)
    return work, inp, out


def _emit(events_path, embed, event, **kw):
    rec = {"event": str(event), "ts": _utc(), "task": TASK_ID,
           "header": embed.get("header", HEADER),
           "banner": BANNER, "stamp": STAMP}
    rec.update(C.py(kw))
    with open(events_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(C.py(rec), sort_keys=True, default=str) + "\n")
        fh.flush()


def find_one(input_root, name):
    hits = [p for p in Path(input_root).rglob(str(name)) if p.is_file()]
    if len(hits) != 1:
        raise E.EvalError("input_file_match_count",
                          {"name": str(name), "n": len(hits)})
    return hits[0]


def _check_pin(path, pin, label):
    raw = Path(path).read_bytes()
    sha = C.sha256_bytes(raw)
    if pin:
        if pin.get("bytes") is not None and len(raw) != int(pin["bytes"]):
            raise E.EvalError("input_bytes_mismatch",
                              {"label": label, "observed": len(raw)})
        if pin.get("sha256") and sha != str(pin["sha256"]).lower():
            raise E.EvalError("input_sha256_mismatch",
                              {"label": label, "observed": sha})
    return {"bytes": int(len(raw)), "sha256": sha}


def load_pad_dinov2(input_root, embed):
    mp = find_one(input_root, "metadata.csv")
    minfo = _check_pin(mp, embed.get("pad_metadata_pin"), "pad_metadata")
    text = mp.read_bytes().decode("utf-8-sig")
    parsed = E.parse_metadata(text)
    records = []
    for r in parsed["records"]:
        records.append({"patient_id": r["patient_id"], "img_id": r["img_id"],
                        "label": int(r["label"]), "biopsied": int(r["biopsied"]),
                        "source": "PAD"})
    fp = find_one(input_root, "features_dinov2ref.npz")
    finfo = _check_pin(fp, embed.get("pad_feature_pin"), "pad_feature")
    with np.load(str(fp), allow_pickle=False) as z:
        X = np.asarray(z["embed"], dtype=np.float64)
    if X.shape != (len(records), 768):
        raise E.EvalError("pad_feature_shape", {"shape": list(X.shape)})
    return records, X, {"metadata": minfo, "feature": finfo}


# --------------------------------------------------------------------------- #
# Stage-1 mode: PAD-UFES-20 Arms A and C reproduction
# --------------------------------------------------------------------------- #
def run_pad_repro(embed):
    work, inp, out = _paths(embed)
    events = out / "stage1_pad_events.jsonl"
    t0 = time.time()
    _emit(events, embed, "pad_repro_start")
    records, X, infos = load_pad_dinov2(inp, embed)
    cohort = C.build_cohort(records)
    per_part = {}
    timings = {}
    for salt in PAD_PARTITIONS:
        ts = time.time()
        shard = G.run_partition_shard(
            cohort, X, "dinov2", salt, solver_mode="scipy", n_draws=0,
            poolings=("max",), include_s=False,
            allowed_partitions=PAD_PARTITIONS)
        per_part[salt] = G.scores_for_gap_check(cohort, shard)
        timings[salt] = round(float(time.time() - ts), 3)
        _emit(events, embed, "pad_partition_done", salt=salt,
              seconds=timings[salt], gap_A=per_part[salt]["gap_A"],
              gap_C=per_part[salt]["gap_C"])
    gap_a = float(np.mean([per_part[s]["gap_A"] for s in PAD_PARTITIONS]))
    gap_c = float(np.mean([per_part[s]["gap_C"] for s in PAD_PARTITIONS]))
    exp_a = float(embed["expected_gap_A"])
    exp_c = float(embed["expected_gap_C"])
    res = {
        "header": embed.get("header", HEADER), "banner": BANNER,
        "stamp": STAMP, "task": TASK_ID, "created_utc": _utc(),
        "mode": "pad_repro", "cell": C.PRIMARY_CELL,
        "synthetic": False, "dataset": "PAD-UFES-20 (existing private Kaggle datasets)",
        "inputs": {k: {"bytes": v["bytes"], "sha256": v["sha256"]}
                   for k, v in infos.items()},
        "observed": {
            "gap_A": gap_a, "gap_C": gap_c,
            "gap_A_6dp": "%.6f" % gap_a, "gap_C_6dp": "%.6f" % gap_c,
            "per_partition_gap_A": {s: per_part[s]["gap_A"]
                                    for s in PAD_PARTITIONS},
            "per_partition_gap_C": {s: per_part[s]["gap_C"]
                                    for s in PAD_PARTITIONS},
        },
        "expected": {
            "gap_A": exp_a, "gap_C": exp_c,
            "gap_A_6dp": str(embed.get("expected_gap_A_6dp", "0.102041")),
            "gap_C_6dp": str(embed.get("expected_gap_C_6dp", "0.033195")),
        },
        "checks": {
            "gap_A_abs_diff": float(abs(gap_a - exp_a)),
            "gap_C_abs_diff": float(abs(gap_c - exp_c)),
            "gap_A_6dp_matches": bool("%.6f" % gap_a
                                      == str(embed.get("expected_gap_A_6dp",
                                                       "0.102041"))),
            "gap_C_6dp_matches": bool("%.6f" % gap_c
                                      == str(embed.get("expected_gap_C_6dp",
                                                       "0.033195"))),
        },
        "timings_s": timings,
        "elapsed_s": round(float(time.time() - t0), 3),
    }
    res["pass"] = bool(res["checks"]["gap_A_6dp_matches"]
                       and res["checks"]["gap_C_6dp_matches"])
    sha = C.write_json_atomic(out / "stage1_pad_check.json", res)
    _emit(events, embed, "pad_repro_done", elapsed_s=res["elapsed_s"],
          pass_=res["pass"], sha256=sha)
    if not res["pass"]:
        raise E.EvalError("pad_reproduction_check_failed", {
            "gap_A_abs_diff": res["checks"]["gap_A_abs_diff"],
            "gap_C_abs_diff": res["checks"]["gap_C_abs_diff"]})
    return 0


# --------------------------------------------------------------------------- #
# Stage-1 mode: float64 GPU solver agreement (no AUROC values printed)
# --------------------------------------------------------------------------- #
def _make_synthetic_agreement(seed=12345):
    rng = np.random.default_rng(int(seed))
    n_tr, n_ev, d = 200, 120, 16
    X = rng.normal(size=(n_tr + n_ev, d))
    y = (rng.random(n_tr + n_ev) < 0.35).astype(np.float64)
    X[y == 1] += 0.7
    pids = ["SYN%04d" % (i % 60) for i in range(n_tr + n_ev)]
    return (X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:].astype(np.int64),
            pids[n_tr:])


def engine_fold_agreement(cohort, X, salt, fold, device):
    """Engine-level agreement on one real training fold (selected lambda)."""
    import r1b_solver as S
    pf = C.patient_folds(cohort, salt)
    folds_img = pf[cohort["img_pat_idx"]]
    train_rows = np.flatnonzero(folds_img != int(fold))
    eval_rows = np.flatnonzero(folds_img == int(fold))
    cohort2 = dict(cohort)
    cohort2["_folds_img"] = folds_img
    ref_solver = S.BatchSolver(X, mode="scipy")
    fast_solver = S.BatchSolver(X, mode="torch", device=device)
    ref = G.fit_loop(cohort2, ref_solver, train_rows, eval_rows, int(fold),
                     poolings=("max", "mean"), want_inner_oof=False)
    fast = G.fit_loop(cohort2, fast_solver, train_rows, eval_rows, int(fold),
                      poolings=("max", "mean"), want_inner_oof=False)
    pids = [cohort["image_pids"][int(i)] for i in eval_rows]
    y_eval = cohort["image_label"][eval_rows]
    per = {}
    maxdiff = 0.0
    lambdas_equal = True
    for pl in ("max", "mean"):
        lr = float(ref[pl]["lambda"])
        lf = float(fast[pl]["lambda"])
        eq = bool(lr == lf)
        lambdas_equal = lambdas_equal and eq
        _, sc_ref, yl = E.patient_aggregate(pids, y_eval,
                                            ref[pl]["prob_eval"], pooling=pl)
        _, sc_fast, _ = E.patient_aggregate(pids, y_eval,
                                            fast[pl]["prob_eval"], pooling=pl)
        d = abs(float(E.auroc(yl, sc_ref)) - float(E.auroc(yl, sc_fast)))
        maxdiff = max(maxdiff, d)
        per[pl] = {
            "lambda_scipy": lr, "lambda_torch": lf,
            "lambdas_equal": eq,
            "patient_auroc_abs_diff": float(d),
            "prob_max_abs_diff": float(np.max(np.abs(
                np.asarray(ref[pl]["prob_eval"], dtype=np.float64)
                - np.asarray(fast[pl]["prob_eval"], dtype=np.float64)))),
            "k_inner": int(ref[pl]["k_inner"]),
        }
    return {
        "dataset": "PAD-UFES-20 dinov2ref, Arm A fold 0 p0-split-01",
        "mode": "engine_selected_lambda_inner_cv",
        "n_train_images": int(train_rows.size),
        "n_eval_images": int(eval_rows.size),
        "n_penalties": len(C.LAMBDA_GRID),
        "poolings": ["max", "mean"],
        "max_patient_auroc_abs_diff": float(maxdiff),
        "lambdas_equal": bool(lambdas_equal),
        "per_pooling": per,
        "pass": bool(maxdiff <= 1e-4 and lambdas_equal),
    }


def run_agreement(embed):
    work, inp, out = _paths(embed)
    events = out / "stage1_agreement_events.jsonl"
    t0 = time.time()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = None
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
    parts = [str(x) for x in embed.get("agreement_parts",
                                        ["synthetic", "real"])]
    _emit(events, embed, "agreement_start", torch=torch.__version__,
          device=device, gpu=gpu_name, parts=parts)
    lambdas = list(C.LAMBDA_GRID)
    res = {
        "header": embed.get("header", HEADER), "banner": BANNER,
        "stamp": STAMP, "task": TASK_ID, "created_utc": _utc(),
        "mode": "agreement", "synthetic_data": bool(
            embed.get("agreement_synthetic_dataset", False)),
        "device": device, "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "tolerance": 1e-4,
        "auroc_values_printed": False,
        "parts": parts,
        "inputs": {},
    }
    all_pass = True
    if "synthetic" in parts:
        Xtr, ytr, Xev, yev, pids = _make_synthetic_agreement()
        ts = time.time()
        syn = solver_agreement_synthetic_and_real(
            Xtr, ytr, Xev, yev, pids, lambdas, device=device,
            pooling=("max", "mean"))
        syn["elapsed_s"] = round(float(time.time() - ts), 3)
        _emit(events, embed, "agreement_synthetic_done",
              max_diff=syn["max_patient_auroc_abs_diff"], pass_=syn["pass"],
              seconds=syn["elapsed_s"])
        res["synthetic"] = syn
        all_pass = all_pass and bool(syn["pass"])
    if "real" in parts:
        # real PAD training fold (Arm A, fold 0 of p0-split-01)
        records, X, infos = load_pad_dinov2(inp, embed)
        cohort = C.build_cohort(records)
        pf = C.patient_folds(cohort, "p0-split-01")
        folds_img = pf[cohort["img_pat_idx"]]
        tr_rows = np.flatnonzero(folds_img != 0)
        ev_rows = np.flatnonzero(folds_img == 0)
        tr = time.time()
        if str(embed.get("agreement_mode", "all_penalties")) == "engine_fold":
            real = engine_fold_agreement(cohort, X, "p0-split-01", 0, device)
        else:
            real = solver_agreement_synthetic_and_real(
                X[tr_rows], cohort["image_label"][tr_rows].astype(np.float64),
                X[ev_rows], cohort["image_label"][ev_rows],
                [cohort["image_pids"][int(i)] for i in ev_rows], lambdas,
                device=device, pooling=("max", "mean"),
                diagnose_scipy=bool(embed.get("diagnose_scipy", False)))
            real["dataset"] = ("PAD-UFES-20 dinov2ref, Arm A fold 0 "
                               "p0-split-01")
            real["n_train_images"] = int(tr_rows.size)
            real["n_eval_images"] = int(ev_rows.size)
        real["elapsed_s"] = round(float(time.time() - tr), 3)
        _emit(events, embed, "agreement_real_done",
              max_diff=real["max_patient_auroc_abs_diff"], pass_=real["pass"],
              seconds=real["elapsed_s"])
        res["real_fold"] = real
        res["inputs"] = {k: {"bytes": v["bytes"], "sha256": v["sha256"]}
                         for k, v in infos.items()}
        all_pass = all_pass and bool(real["pass"])
    res["elapsed_s"] = round(float(time.time() - t0), 3)
    res["pass"] = bool(all_pass)
    sha = C.write_json_atomic(out / "stage1_agreement.json", res)
    _emit(events, embed, "agreement_done", elapsed_s=res["elapsed_s"],
          pass_=res["pass"], sha256=sha)
    if not res["pass"]:
        raise E.EvalError("solver_agreement_failed", {
            "parts": parts})
    return 0


# --------------------------------------------------------------------------- #
# Stage-2 dataset loader (layout supplied in embed from the p0-r1a report)
# --------------------------------------------------------------------------- #
def _as_bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n", "", "nan", "none", "missing",
             "unknown", "not available", "indeterminate"):
        return False
    try:
        return float(s) != 0.0
    except ValueError:
        return False


def _read_metadata(path, layout):
    path = Path(path)
    cols = layout.get("columns") or {}
    fmt = str(layout.get("format", "")).lower()
    if fmt == "":
        fmt = "npz" if path.suffix.lower() == ".npz" else (
            "json" if path.suffix.lower() == ".json" else "csv")
    if fmt == "csv":
        text = path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
    elif fmt == "json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and isinstance(obj.get("records"), list):
            rows = obj["records"]
        elif isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict) and isinstance(obj.get("rows"), list):
            rows = obj["rows"]
        else:
            raise E.EvalError("metadata_json_format", {})
    elif fmt == "npz":
        with np.load(str(path), allow_pickle=False) as z:
            keys = list(z.files)
            n = len(z[keys[0]]) if keys else 0
            # find image-level length among keys
            n = max(len(z[k]) for k in keys)
            arrays = {}
            for k in keys:
                a = z[k]
                if isinstance(a, np.ndarray) and a.shape[0] == n:
                    arrays[k] = a
            cl = cols
            def col(name, default=None):
                key = cl.get(name, default if default is not None else name)
                if key in arrays:
                    return arrays[key]
                for k in arrays:
                    if k.lower() == str(key).lower():
                        return arrays[k]
                raise E.EvalError("metadata_column_missing",
                                  {"column": name, "key": str(key),
                                   "keys": keys[:20]})
            pids = col("patient_id")
            imgs = col("img_id", "image_id")
            labels = col("label", "target")
            bio = col("biopsied") if ("biopsied" in cl or any(
                k.lower() == "biopsied" for k in arrays)) else None
            conf = col("confirm_type") if ("confirm_type" in cl or any(
                k.lower() in ("confirm_type", "diagnosis_confirm_type")
                for k in arrays)) else None
            src = col("source") if ("source" in cl or any(
                k.lower() in ("source", "attribution") for k in arrays)
            ) else None
            rows = []
            for i in range(n):
                rows.append({
                    "patient_id": pids[i].decode() if isinstance(
                        pids[i], bytes) else pids[i],
                    "img_id": imgs[i].decode() if isinstance(
                        imgs[i], bytes) else imgs[i],
                    "label": labels[i],
                    "biopsied": (bio[i] if bio is not None else None),
                    "confirm_type": (conf[i] if conf is not None else None),
                    "source": (src[i].decode() if isinstance(src[i], bytes)
                               else src[i]) if src is not None else None,
                })
    else:
        raise E.EvalError("metadata_format_unknown", {"format": fmt})
    out = []
    for r in rows:
        if not isinstance(r, dict):
            raise E.EvalError("metadata_row_type", {})
        pid = r.get(cols.get("patient_id", "patient_id"))
        img = r.get(cols.get("img_id", "img_id"), r.get("image_id"))
        lab_raw = r.get(cols.get("label", "label"),
                        r.get(cols.get("target", "target")))
        if pid is None or lab_raw is None:
            raise E.EvalError("metadata_required_missing", {})
        conf_raw = r.get(cols.get("confirm_type", "confirm_type"),
                         r.get("confirm_type",
                               r.get("diagnosis_confirm_type")))
        bio_raw = r.get(cols.get("biopsied", "biopsied"), r.get("biopsied"))
        if bio_raw is None:
            if conf_raw is not None:
                bio = 1 if str(conf_raw).strip().lower() == "histopathology" \
                    else 0
            else:
                raise E.EvalError("biopsied_flag_missing", {})
        else:
            bio = 1 if _as_bool(bio_raw) else 0
        src = r.get(cols.get("source", "source"),
                    r.get("source", r.get("attribution")))
        confirm_missing = 1 if (conf_raw is None or str(conf_raw).strip() == ""
                                or str(conf_raw).strip().lower() in
                                ("nan", "none", "missing", "unknown")) else 0
        out.append({
            "patient_id": str(pid), "img_id": str(img),
            "label": 1 if _as_bool(lab_raw) else 0,
            "biopsied": int(bio),
            "source": "MISSING" if src is None or str(src).strip() == ""
            else str(src),
            "confirm_type": "" if conf_raw is None else str(conf_raw),
            "confirm_missing": int(confirm_missing),
        })
    return out


def _read_feature_file(path, layout):
    path = Path(path)
    arr_name = layout.get("array")
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(str(path), allow_pickle=False),
                          dtype=np.float64)
    with np.load(str(path), allow_pickle=False) as z:
        if arr_name is None:
            for cand in ("embed", "features", "arr_0", "X"):
                if cand in z.files:
                    arr_name = cand
                    break
        if arr_name is None:
            if len(z.files) == 1:
                arr_name = z.files[0]
            else:
                raise E.EvalError("feature_array_name_missing",
                                  {"file": path.name, "keys": list(z.files)})
        return np.asarray(z[arr_name], dtype=np.float64)


def load_isic_dataset(input_root, embed):
    layout = embed.get("dataset_layout") or {}
    meta_cfg = layout.get("metadata") or {}
    meta_file = meta_cfg.get("file") or "metadata.npz"
    meta_path = find_one(input_root, meta_file)
    meta_pin = (embed.get("dataset_pins") or {}).get("metadata")
    meta_pinfo = _check_pin(meta_path, meta_pin, "metadata")
    rows = _read_metadata(meta_path, meta_cfg)
    drop_missing = bool(embed.get("drop_confirm_missing", False))
    if drop_missing:
        rows = [r for r in rows if int(r.get("confirm_missing", 0)) == 0]
    full_rows = _read_metadata(meta_path, meta_cfg)
    n_missing_confirm = int(sum(int(r.get("confirm_missing", 0))
                                for r in full_rows))
    feats = {}
    widths = {}
    for enc in C.BACKBONES:
        cfg = (layout.get("features") or {}).get(enc) or {}
        fn = cfg.get("file")
        if not fn:
            raise E.EvalError("feature_file_not_configured", {"encoder": enc})
        fp = find_one(input_root, fn)
        pin = (embed.get("dataset_pins") or {}).get(enc) or {}
        pinfo = _check_pin(fp, pin, "features_" + enc)
        X = _read_feature_file(fp, cfg)
        if drop_missing:
            keep = np.array([int(r.get("confirm_missing", 0)) == 0
                             for r in full_rows], dtype=bool)
            X = X[keep]
        if X.shape[0] != len(rows):
            raise E.EvalError("feature_row_mismatch",
                              {"encoder": enc, "shape": list(X.shape),
                               "n_rows": len(rows)})
        if not np.all(np.isfinite(X)):
            raise E.EvalError("feature_non_finite", {"encoder": enc})
        feats[enc] = X
        widths[enc] = int(X.shape[1])
    info = {
        "metadata_file": meta_path.name,
        "metadata_bytes": int(meta_pinfo["bytes"]),
        "metadata_sha256": meta_pinfo["sha256"],
        "n_rows_used": len(rows),
        "n_rows_full": len(full_rows),
        "n_confirm_missing": n_missing_confirm,
        "drop_confirm_missing": drop_missing,
        "feature_dims": widths,
    }
    return rows, feats, info


# --------------------------------------------------------------------------- #
# Stage-2 mode: shard (encoder x partition)
# --------------------------------------------------------------------------- #
EXPECTED_STAGE2_COUNTS = {
    "n_images": 32231, "n_patients": 2040,
    "n_positive_patients": 423, "n_negative_patients": 1617,
    "n_retained_negatives": 476, "n_removed_negatives": 1141,
}


def _assert_stage2_cohort(cohort, embed):
    got = C.compute_counts(cohort)
    exp = dict(EXPECTED_STAGE2_COUNTS)
    exp.update(embed.get("expected_counts") or {})
    failures = {}
    for k, want in exp.items():
        if int(got.get(k, -1)) != int(want):
            failures[k] = {"observed": got.get(k), "expected": want}
    n_pos_img_biop = int(sum(
        1 for i in range(cohort["n_images"])
        if int(cohort["image_label"][i]) == 1
        and int(cohort["image_biopsied"][i]) != 1))
    if n_pos_img_biop != 0:
        failures["positive_images_not_all_biopsied"] = n_pos_img_biop
    if failures:
        raise E.EvalError("stage2_cohort_counts_mismatch",
                          {"failures": failures})
    return {"ok": True, "checked": exp,
            "observed": {k: int(got[k]) for k in exp}}


def run_shards(embed):
    work, inp, out = _paths(embed)
    shards_dir = work / "out_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = Path(os.environ.get(
        "R1B_PROGRESS_DIR", str(work / "progress")))
    progress_dir.mkdir(parents=True, exist_ok=True)
    staged_progress = 0
    if Path(inp).is_dir():
        for p in sorted(Path(inp).rglob("progress-*.npz")):
            dst = progress_dir / p.name
            if not dst.is_file():
                dst.write_bytes(p.read_bytes())
                staged_progress += 1
    events = shards_dir / "shard_events.jsonl"
    t0 = time.time()
    rows, feats, info = load_isic_dataset(inp, embed)
    cohort = C.build_cohort(rows)
    cohort_assert = _assert_stage2_cohort(cohort, embed)
    extra_counts = {
        "n_confirm_type_missing_images": info["n_confirm_missing"],
        "drop_confirm_missing": bool(info["drop_confirm_missing"]),
    }
    shard_list = embed.get("shards") or []
    if not shard_list:
        raise E.EvalError("no_shards_requested", {})
    n_draws = int(embed.get("n_draws", C.N_DRAWS_PLANNED))
    solver_mode = str(embed.get("solver_mode", "torch"))
    device = str(embed.get("device", "auto"))
    results = []
    for spec in shard_list:
        enc = G.canonical_encoder(spec["encoder"])
        part = str(spec["partition"])
        if part not in C.PARTITIONS:
            raise E.EvalError("partition_invalid", {"partition": part})
        ts = time.time()
        checkpoint_path = progress_dir / (
            "progress-%s-%s.npz" % (enc, part))
        shard = G.run_partition_shard(
            cohort, feats[enc], enc, part, solver_mode=solver_mode,
            device=device, solver_opts=embed.get("solver_opts") or {},
            n_draws=n_draws, include_s=True,
            allowed_partitions=C.PARTITIONS,
            checkpoint_path=checkpoint_path,
            progress=lambda ev, **kw: _emit(events, embed, ev, **kw))
        name = C.shard_name(enc, part)
        path = shards_dir / name
        meta = {
            "encoder": enc, "partition": part, "n_draws": int(n_draws),
            "solver_mode": solver_mode,
            "timings": shard["timings"],
            "elapsed_s": shard["elapsed_s"],
            "mask_checks_all_pass": bool(all(
                v["all_pass"] for v in shard["mask_checks"].values())),
            "lambda_info": shard["lambda_info"],
            "cohort_counts": C.compute_counts(cohort, extra_counts),
            "cohort_assert": cohort_assert,
            "dataset_info": info,
            "synthetic": bool(embed.get("synthetic", False)),
            "memory": shard.get("memory", {}),
            "resume": shard.get("resume", {}),
            "staged_progress_files": int(staged_progress),
            "created_utc": _utc(),
        }
        sinfo = C.save_shard_npz(
            path, patient_ids=cohort["patient_ids"], encoder=enc,
            partition=part, cells=shard["cells"],
            scores_A=shard["scores_A"], scores_C=shard["scores_C"],
            scores_S=shard["scores_S"], scores_Simg=shard["scores_Simg"],
            scores_B=shard["scores_B"], scores_Cbio=shard["scores_Cbio"],
            fold_thresholds_A=shard["fold_thresholds_A"], meta=meta)
        jinfo = {"shard": name, **sinfo, "encoder": enc,
                 "partition": part, "n_draws": int(n_draws),
                 "elapsed_s": shard["elapsed_s"],
                 "timings": shard["timings"],
                 "created_utc": _utc()}
        C.write_json_atomic(shards_dir / (name[:-4] + ".json"), jinfo)
        results.append(jinfo)
        _emit(events, embed, "shard_saved", shard=name,
              seconds=shard["elapsed_s"], sha256=sinfo["sha256"])
    C.write_json_atomic(shards_dir / "shards_index.json", {
        "header": embed.get("header", HEADER), "task": TASK_ID,
        "created_utc": _utc(), "n_draws": int(n_draws),
        "shards": results, "dataset_info": info,
        "elapsed_s": round(float(time.time() - t0), 3),
        "synthetic": bool(embed.get("synthetic", False)),
    })
    return 0


# --------------------------------------------------------------------------- #
# Stage-2 mode: merge (requires labels/source on the VM)
# --------------------------------------------------------------------------- #
def run_merge(embed):
    work, inp, out = _paths(embed)
    events = out / "merge_events.jsonl"
    t0 = time.time()
    rows, feats, info = load_isic_dataset(inp, embed)
    cohort = C.build_cohort(rows)
    cohort_assert = _assert_stage2_cohort(cohort, embed)
    extra_counts = {
        "n_confirm_type_missing_images": info["n_confirm_missing"],
        "drop_confirm_missing": bool(info["drop_confirm_missing"]),
    }
    # locate shard npz files in input dataset(s) and local shard dirs
    shard_paths = []
    for root in [inp, work / "shards_in", work / "out_shards"]:
        if Path(root).is_dir():
            shard_paths.extend(sorted(Path(root).rglob("shard-*.npz")))
    # remove duplicates by name, prefer mount
    by_name = {}
    for p in shard_paths:
        by_name.setdefault(p.name, p)
    shards = [C.load_shard_npz(by_name[n]) for n in sorted(by_name)]
    if not shards:
        raise E.EvalError("no_shards_found", {})
    n_draws_final = int(embed.get("n_draws_final",
                                  embed.get("n_draws", C.N_DRAWS_PLANNED)))
    if n_draws_final < C.N_DRAWS_MIN or n_draws_final > C.N_DRAWS_PLANNED:
        raise E.EvalError("n_draws_final_invalid",
                          {"n_draws": n_draws_final})
    for sh in shards:
        if sh["scores_S"].shape[1] < n_draws_final:
            raise E.EvalError("shard_too_few_draws", {
                "encoder": sh["encoder"], "partition": sh["partition"],
                "have": int(sh["scores_S"].shape[1]),
                "need": int(n_draws_final)})
        sh["scores_S"] = sh["scores_S"][:, :n_draws_final, :]
        sh["scores_Simg"] = sh["scores_Simg"][:, :n_draws_final, :]
    per_partition = C.merge_shards(shards, cohort)
    plans = {s: C.build_partition_plan(cohort, s, n_draws_final)
             for s in C.PARTITIONS}
    training_counts = C.summarize_training_counts(cohort, plans)
    workers = int(os.environ.get("R1B_WORKERS",
                                 str(embed.get("workers", 4))))
    doc = C.assemble_results(
        cohort, per_partition, n_draws_final, inputs={
            "dataset_info": info,
            "cohort_assert": cohort_assert,
            "shards": {p.name: C.sha256_file(p)
                       for p in [by_name[n] for n in sorted(by_name)]},
            "protocol_sha256": embed.get("protocol_sha256"),
            "freeze_sha256": embed.get("freeze_sha256"),
        }, extra_counts=extra_counts, training_counts=training_counts,
        n_boot=int(embed.get("n_boot", C.BOOT_N)),
        seed=int(embed.get("seed", C.BOOT_SEED)),
        alpha=float(embed.get("alpha", C.ALPHA)), workers=workers)
    res_sha = C.write_json_atomic(out / "r1_results.json", doc)
    scores_info = C.save_schema_scores_npz(out / "r1_scores.npz", cohort,
                                           per_partition, n_draws_final)
    tables = C.render_tables_md(doc, results_rel="out/r1_results.json",
                                results_sha256=res_sha)
    tables_sha = C.write_text_atomic(out / "r1_tables.md", tables)
    verify = {
        "header": embed.get("header", HEADER), "task": TASK_ID,
        "created_utc": _utc(),
        "results_sha256": res_sha,
        "tables_sha256": tables_sha,
        "scores": scores_info,
        "n_boot": int(embed.get("n_boot", C.BOOT_N)),
        "n_draws": int(n_draws_final),
        "shard_columns": [p.name for p in
                          [by_name[n] for n in sorted(by_name)]],
        "all_shards_mask_checks_pass": bool(all(
            (C.load_shard_npz(by_name[n])["meta"].get(
                "mask_checks_all_pass") is True) for n in by_name)),
        "elapsed_s": round(float(time.time() - t0), 3),
    }
    C.write_json_atomic(out / "r1_manifest.json", verify)
    _emit(events, embed, "merge_done", results_sha256=res_sha,
          elapsed_s=verify["elapsed_s"])
    return 0


def kernel_main(embed):
    mode = str(embed.get("mode", ""))
    if mode == "pad_repro":
        return run_pad_repro(embed)
    if mode == "agreement":
        return run_agreement(embed)
    if mode == "shards":
        return run_shards(embed)
    if mode == "merge":
        return run_merge(embed)
    if mode == "rehearsal":
        import rehearse as R
        work, inp, out = _paths(embed)
        return R.kernel_rehearsal(embed, work, out)
    raise E.EvalError("mode_unknown", {"mode": mode})
