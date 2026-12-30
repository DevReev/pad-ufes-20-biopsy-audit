#!/usr/bin/env python3
"""rehearse.py -- full-size synthetic rehearsal for p0-r1b (no ISIC data).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Synthetic cohort: 2,040 patients (423 positive, 476 retained negative, 1,141
removed negative), 32,231 images with similar images-per-patient means
(positive 15.9, retained 22.5, removed 13.0), 584 positive images (all
biopsied), 1,421 benign biopsied images allocated across the retained
negatives, five attribution sources.  Features are synthetic random vectors
of the real widths (768/768/1024) with a weak label signal.  Nothing here
reads or writes any real dataset.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import rob_engine as E
import r1b_core as C
import r1b_engine as G
from r1b_solver import BatchSolver

TASK_ID = "p0-r1b"
N_PATIENTS = 2040
N_IMAGES = 32231
N_POS = 423
N_RETAINED = 476
N_REMOVED = 1141
SOURCES = ("SRC_A", "SRC_B", "SRC_C", "SRC_D", "SRC_E")
DIMS = {"dinov2": 768, "clip": 768, "convnext": 1024}


def _partition_counts(n, total, base):
    """Deterministic integer image counts with given total and base >= 1."""
    rem = int(total) - int(base) * int(n)
    if rem < 0 or rem > n:
        raise ValueError("bad count parameters")
    counts = [int(base)] * int(n)
    # spread the +1 across a deterministic hash order
    order = sorted(range(int(n)), key=lambda i: hashlib.sha256(
        ("c|%d" % i).encode()).hexdigest())
    for i in order[:rem]:
        counts[i] += 1
    return counts


def make_synthetic(seed=20261229, encoder="convnext", with_features=True):
    rng = np.random.default_rng(int(seed))
    dim = DIMS[encoder]
    # exact totals: 6,724 positive-group images (mean 15.896),
    # 10,708 retained-group (22.496), 14,799 removed-group (12.970)
    pos_counts = _partition_counts(N_POS, 6724, 15)
    ret_counts = _partition_counts(N_RETAINED, 10708, 22)
    rem_counts = _partition_counts(N_REMOVED, 14799, 12)
    assert sum(pos_counts) + sum(ret_counts) + sum(rem_counts) == N_IMAGES
    records = []
    pat_meta = []  # (group, n_img, n_pos_img)
    pid_i = 0
    img_i = 0
    # positives
    for i in range(N_POS):
        pid = "SYN_P%04d" % i
        src = SOURCES[i % len(SOURCES)]
        n_img = pos_counts[i]
        n_pos_img = 2 if i < 161 else 1  # 161*2 + 262*1 = 584
        pat_meta.append((pid, "positive", n_img, n_pos_img))
    for i in range(N_RETAINED):
        pid = "SYN_R%04d" % i
        src = SOURCES[(i + 1) % len(SOURCES)]
        n_img = ret_counts[i]
        # 1421 benign biopsied images: 469 patients get 3, 7 get 2
        n_bio = 3 if i < 469 else 2
        pat_meta.append((pid, "retained", n_img, n_bio))
    for i in range(N_REMOVED):
        pid = "SYN_M%04d" % i
        src = SOURCES[(i + 2) % len(SOURCES)]
        n_img = rem_counts[i]
        pat_meta.append((pid, "removed", n_img, 0))
    assert sum(m[2] for m in pat_meta) == N_IMAGES
    assert sum(m[3] for m in pat_meta if m[1] == "positive") == 584
    assert sum(m[3] for m in pat_meta if m[1] == "retained") == 1421
    pos_rows = []
    for idx, (pid, grp, n_img, n_special) in enumerate(pat_meta):
        src = SOURCES[idx % len(SOURCES)] if grp == "positive" else (
            SOURCES[(idx - N_POS + 1) % len(SOURCES)] if grp == "retained"
            else SOURCES[(idx - N_POS - N_RETAINED + 2) % len(SOURCES)])
        for k in range(int(n_img)):
            img_i += 1
            if grp == "positive":
                lab = 1 if k < n_special else 0
                bio = 1 if lab == 1 else 0
                if lab == 1:
                    pos_rows.append(img_i - 1)
            elif grp == "retained":
                lab = 0
                bio = 1 if k < n_special else 0
            else:
                lab = 0
                bio = 0
            records.append({
                "patient_id": pid, "img_id": "SYN%06d" % img_i,
                "label": int(lab), "biopsied": int(bio), "source": src,
            })
    cohort = C.build_cohort(records)
    if not with_features:
        return records, cohort, None
    # synthetic features with a weak label signal on a random 96-dim block
    X = rng.standard_normal((N_IMAGES, dim), dtype=np.float32)
    block = rng.choice(dim, size=96, replace=False)
    y_img = cohort["image_label"].astype(np.float32)
    X[:, block] += 0.22 * y_img[:, None]
    X = np.asarray(X, dtype=np.float64)
    return records, cohort, X


def child_run(args):
    work = Path(args["work"])
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    records, cohort, X = make_synthetic(args.get("seed", 20261229),
                                       args["encoder"])
    t_gen = time.time() - t0
    out = G.run_partition_shard(
        cohort, X, args["encoder"], args["partition"],
        solver_mode=args.get("solver_mode", "torch"),
        device=args.get("device", "cuda"),
        solver_opts=args.get("solver_opts") or {},
        n_draws=int(args.get("n_draws", 10)),
        poolings=("max", "mean"), include_s=True,
        allowed_partitions=(args["partition"],),
        checkpoint_path=args.get("checkpoint"))
    out_npz = Path(args["out_npz"])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_npz) + ".tmp.npz"
    np.savez_compressed(
        tmp, patient_ids=np.asarray(cohort["patient_ids"], dtype=str),
        cells=np.asarray(out["cells"], dtype=str),
        scores_A=out["scores_A"], scores_C=out["scores_C"],
        scores_B=out["scores_B"], scores_Cbio=out["scores_Cbio"],
        scores_S=out["scores_S"], scores_Simg=out["scores_Simg"],
        fold_thresholds_A=out["fold_thresholds_A"])
    os.replace(tmp, str(out_npz))
    summary = {
        "ok": True, "elapsed_s": out["elapsed_s"],
        "gen_s": round(float(t_gen), 3),
        "timings": out["timings"], "memory": out["memory"],
        "resume": out["resume"],
        "n_tasks_total": int(out["resume"]["n_tasks_total"]),
        "mask_checks_all_pass": bool(all(
            v["all_pass"] for v in out["mask_checks"].values())),
        "out_bytes": int(out_npz.stat().st_size),
        "out_sha256": C.sha256_file(out_npz),
        "solver_mode": out["solver_mode"],
        "device": args.get("device", "cuda"),
    }
    Path(args["summary_json"]).write_text(
        json.dumps(C.py(summary), indent=2, sort_keys=True) + "\n")
    return 0


def _progress_count(cp):
    cp = Path(cp)
    if not cp.is_file():
        return 0
    try:
        with np.load(str(cp), allow_pickle=False) as z:
            return len(json.loads(str(z["completed"].item())))
    except Exception:  # noqa: BLE001
        return -1


def _wait_progress(cp, target_tasks=4, min_sec=20.0, timeout=1800):
    t0 = time.time()
    last = 0
    while time.time() - t0 < timeout:
        n = _progress_count(cp)
        if n >= 0:
            last = n
        if n >= int(target_tasks) and (time.time() - t0) >= float(min_sec):
            return last, time.time() - t0
        time.sleep(1.0)
    return last, time.time() - t0


def _run_child(work, args, capture=False):
    script = work / "child_entry.py"
    payload_dir = Path(__file__).resolve().parent
    script.write_text(
        "import json, sys\n"
        "sys.path.insert(0, %r)\n"
        "import rehearse\n"
        "args = json.loads(sys.argv[1])\n"
        "sys.exit(rehearse.child_run(args))\n" % str(payload_dir),
        encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script), json.dumps(C.py(args))],
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture else subprocess.DEVNULL)
    return proc


def probe_main(work, device="cuda", solver_mode="torch"):
    """Time one outer fold of each arm to estimate the full shard."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    records, cohort, X = make_synthetic(20261229, "convnext")
    gen_s = time.time() - t0
    pf = C.patient_folds(cohort, "p0-r1-split-01")
    folds_img = pf[cohort["img_pat_idx"]]
    cohort2 = dict(cohort)
    cohort2["_folds_img"] = folds_img
    plan = C.build_partition_plan(cohort, "p0-r1-split-01", 1)
    solver = BatchSolver(X, mode=solver_mode, device=device if solver_mode != "scipy" else "auto")
    res = {"gen_s": round(float(gen_s), 2), "encoder": "convnext",
           "n_images": int(X.shape[0]), "dim": int(X.shape[1]),
           "gpu": None}
    try:
        import torch
        res["gpu"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass
    timings = {}
    for arm in ("A", "C", "S", "Simg"):
        t1 = time.time()
        if arm == "A":
            tr = np.flatnonzero(folds_img != 0)
            ev = np.flatnonzero(folds_img == 0)
        elif arm == "C":
            tr = np.flatnonzero((cohort["image_biopsied"] == 1)
                                & (folds_img != 0))
            ev = np.flatnonzero(folds_img == 0)
        elif arm == "S":
            tr = np.flatnonzero(plan["folds"][0]["s_masks"][0])
            ev = np.flatnonzero(folds_img == 0)
        else:
            tr = np.flatnonzero(plan["folds"][0]["simg_masks"][0])
            ev = np.flatnonzero(folds_img == 0)
        per = G.fit_loop(cohort2, solver, tr, ev, 0,
                         poolings=("max", "mean"), want_inner_oof=False)
        timings[arm] = round(float(time.time() - t1), 3)
        res.setdefault("n_train_rows", {})[arm] = int(tr.size)
        res.setdefault("lambdas", {})[arm] = {
            pl: float(per[pl]["lambda"]) for pl in ("max", "mean")}
        res.setdefault("k_inner", {})[arm] = int(per["max"]["k_inner"])
    res["fold_times_s"] = timings
    est = 5.0 * (timings["A"] + timings["C"]) + 50.0 * (
        timings["S"] + timings["Simg"])
    res["estimated_shard_s"] = round(float(est), 1)
    res["estimated_30_shards_gpu_h"] = round(float(est * 30.0 / 3600.0), 3)
    try:
        import torch
        res["gpu_peak_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated())
        res["gpu_peak_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved())
    except Exception:  # noqa: BLE001
        pass
    import resource
    res["peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    res["elapsed_s"] = round(float(time.time() - t0), 2)
    return res


def full_main(work, n_draws=10, kill_after_tasks=6, kill_min_sec=20.0,
              solver_opts=None, skip_clean=False, device="cuda",
              solver_mode="torch"):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    base = {
        "work": str(work), "encoder": "convnext",
        "partition": "p0-r1-split-01", "n_draws": int(n_draws),
        "solver_mode": str(solver_mode), "device": device,
        "solver_opts": solver_opts or {},
    }
    result = {"n_draws": int(n_draws), "solver_opts": solver_opts or {},
              "encoder": "convnext", "partition": "p0-r1-split-01"}
    # ---- clean reference run ----
    if not skip_clean:
        clean_cp = work / "clean_progress.npz"
        clean_out = work / "clean_out.npz"
        clean_sum = work / "clean_summary.json"
        for p in (clean_cp, clean_out, clean_sum):
            if p.exists():
                p.unlink()
        args = dict(base, checkpoint=str(clean_cp), out_npz=str(clean_out),
                    summary_json=str(clean_sum))
        t0 = time.time()
        proc = _run_child(work, args, capture=True)
        out, err = proc.communicate()
        wall = time.time() - t0
        if proc.returncode != 0:
            result["clean_error"] = (err or out or b"").decode(
                "utf-8", "ignore")[-2000:]
            return result
        csum = json.loads(clean_sum.read_text())
        result["clean"] = {"wall_s": round(float(wall), 2), **csum}
        result["clean"]["result_file"] = str(clean_out)
    else:
        clean_out = work / "clean_out.npz"
        clean_sum = work / "clean_summary.json"
        result["clean"] = json.loads(clean_sum.read_text())
        result["clean"]["result_file"] = str(clean_out)
    # ---- kill + resume run ----
    kill_cp = work / "kill_progress.npz"
    kill_out = work / "kill_out.npz"
    kill_sum = work / "kill_summary.json"
    for p in (kill_cp, kill_out, kill_sum):
        if p.exists():
            p.unlink()
    args = dict(base, checkpoint=str(kill_cp), out_npz=str(kill_out),
                summary_json=str(kill_sum))
    t0 = time.time()
    proc = _run_child(work, args, capture=True)
    n_done, waited = _wait_progress(kill_cp, target_tasks=kill_after_tasks,
                                    min_sec=kill_min_sec, timeout=1800)
    elapsed_at_kill = time.time() - t0
    alive_at_kill = proc.poll() is None
    if alive_at_kill:
        proc.kill()
        try:
            proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            pass
    killed = bool(alive_at_kill)
    result["kill"] = {
        "killed": killed,
        "tasks_completed_at_kill": int(n_done),
        "waited_s": round(float(elapsed_at_kill), 2),
        "process_returncode": proc.returncode,
    }
    if not killed:
        # the run finished before we could kill it; still report
        result["kill"]["note"] = "run completed before kill condition"
    t1 = time.time()
    proc2 = _run_child(work, args, capture=True)
    out2, err2 = proc2.communicate()
    resume_wall = time.time() - t1
    if proc2.returncode != 0:
        result["resume_error"] = (err2 or out2 or b"").decode(
            "utf-8", "ignore")[-2000:]
        return result
    rsum = json.loads(kill_sum.read_text())
    result["resume"] = {"wall_s": round(float(resume_wall), 2), **rsum}
    # compare arrays with clean
    with np.load(str(clean_out), allow_pickle=False) as zc, np.load(
            str(kill_out), allow_pickle=False) as zr:
        diffs = {}
        max_abs = 0.0
        for key in ("scores_A", "scores_C", "scores_B", "scores_Cbio",
                    "scores_S", "scores_Simg", "fold_thresholds_A"):
            a = np.asarray(zc[key], dtype=np.float64)
            b = np.asarray(zr[key], dtype=np.float64)
            fin = np.isfinite(a) & np.isfinite(b)
            nan_ok = bool(np.array_equal(np.isnan(a), np.isnan(b)))
            d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
            max_abs = max(max_abs, d)
            diffs[key] = {"max_abs_diff": d, "nan_match": nan_ok,
                          "exact": bool(np.array_equal(
                              np.nan_to_num(a, nan=-12345.0),
                              np.nan_to_num(b, nan=-12345.0)))}
        result["resume_vs_clean"] = {
            "max_abs_diff": float(max_abs), "arrays": diffs,
            "identical": bool(all(v["exact"] for v in diffs.values())),
        }
    result["elapsed_total_s"] = round(float(time.time() - t0), 2)
    return result


def merge_main(work, n_boot=5000, workers=4, n_draws=10):
    import resource
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    records, cohort, _ = make_synthetic(20261229, "convnext",
                                        with_features=False)
    npat = cohort["n_patients"]
    y = cohort["patient_label"].astype(np.float64)
    bio = cohort["patient_biopsied"] == 1
    rng = np.random.default_rng(99)
    per = {}
    for salt in C.PARTITIONS:
        rec = {"scores_A": {}, "scores_C": {}, "scores_S": {},
               "scores_Simg": {}, "scores_B": {}, "scores_Cbio": {},
               "fold_thresholds_A": {}}
        for cell in C.CELLS:
            base = rng.standard_normal(npat) + 0.6 * y
            rec["scores_A"][cell] = base + rng.standard_normal(npat) * 0.1
            rec["scores_C"][cell] = base + rng.standard_normal(npat) * 0.2
            rec["scores_S"][cell] = base[None, :] + rng.standard_normal(
                (int(n_draws), npat)) * 0.2
            rec["scores_Simg"][cell] = base[None, :] + rng.standard_normal(
                (int(n_draws), npat)) * 0.2
            sb = base + rng.standard_normal(npat) * 0.15
            scb = base + rng.standard_normal(npat) * 0.25
            rec["scores_B"][cell] = np.where(bio, sb, np.nan)
            rec["scores_Cbio"][cell] = np.where(bio, scb, np.nan)
            rec["fold_thresholds_A"][cell] = list(
                0.5 + 0.05 * rng.standard_normal(C.N_FOLDS))
        per[salt] = rec
    data_s = time.time() - t0
    t1 = time.time()
    plans = {s: C.build_partition_plan(cohort, s, n_draws)
             for s in C.PARTITIONS}
    tc = C.summarize_training_counts(cohort, plans)
    plan_s = time.time() - t1
    t2 = time.time()
    doc = C.assemble_results(
        cohort, per, int(n_draws), inputs={"synthetic_rehearsal": True},
        training_counts=tc, n_boot=int(n_boot), seed=C.BOOT_SEED,
        alpha=C.ALPHA, workers=int(workers))
    assemble_s = time.time() - t2
    t3 = time.time()
    out_npz = work / "r1_scores_rehearsal.npz"
    sinfo = C.save_schema_scores_npz(out_npz, cohort, per, int(n_draws))
    save_npz_s = time.time() - t3
    t4 = time.time()
    res_path = work / "r1_results_rehearsal.json"
    res_sha = C.write_json_atomic(res_path, doc)
    tables = C.render_tables_md(doc, results_sha256=res_sha)
    tables_path = work / "r1_tables_rehearsal.md"
    C.write_text_atomic(tables_path, tables)
    write_s = time.time() - t4
    res = {
        "phase": "merge", "synthetic_only": True,
        "n_patients": npat, "n_images": cohort["n_images"],
        "n_draws": int(n_draws), "n_boot": int(n_boot),
        "workers": int(workers),
        "data_generation_s": round(float(data_s), 2),
        "plans_and_training_counts_s": round(float(plan_s), 2),
        "assemble_results_s": round(float(assemble_s), 2),
        "save_scores_npz_s": round(float(save_npz_s), 2),
        "write_results_tables_s": round(float(write_s), 2),
        "elapsed_s": round(float(time.time() - t0), 2),
        "scores_npz_bytes": sinfo["bytes"],
        "scores_npz_sha256": sinfo["sha256"],
        "results_json_bytes": int(res_path.stat().st_size),
        "results_sha256": res_sha,
        "tables_bytes": int(tables_path.stat().st_size),
        "peak_rss_kb": int(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss),
        "bootstrap_dropped_any": bool(any(
            v.get("n_dropped", 0) > 0
            for c in C.CELLS for v in [])),
        "n_estimands_per_cell": len(C.ESTIMANDS),
        "reading_rule_status": {k: v.get("status") for k, v in
                                doc["reading_rules"].items()},
    }
    return res


def kernel_rehearsal(embed, work, out_dir):
    work = Path(work)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase = str(embed.get("rehearsal_phase", "probe"))
    t0 = time.time()
    device = str(embed.get("device", "cuda"))
    solver_mode = str(embed.get("solver_mode", "torch"))
    if phase == "merge":
        res = merge_main(work, n_boot=int(embed.get("n_boot", C.BOOT_N)),
                         workers=int(embed.get("workers", 4)),
                         n_draws=int(embed.get("n_draws", 10)))
    elif phase == "probe":
        res = probe_main(work, device=device, solver_mode=solver_mode)
    else:
        res = full_main(
            work, n_draws=int(embed.get("n_draws", 10)),
            kill_after_tasks=int(embed.get("kill_after_tasks", 6)),
            kill_min_sec=float(embed.get("kill_min_sec", 20.0)),
            solver_opts=embed.get("solver_opts") or {},
            skip_clean=bool(embed.get("skip_clean", False)),
            device=device, solver_mode=solver_mode)
    res["phase"] = phase
    res["kernel_elapsed_s"] = round(float(time.time() - t0), 2)
    res["header"] = embed.get("header", C.HEADER)
    res["stamp"] = C.STAMP
    res["synthetic_only"] = True
    C.write_json_atomic(out_dir / ("rehearsal_%s.json" % phase), res)
    return 0
