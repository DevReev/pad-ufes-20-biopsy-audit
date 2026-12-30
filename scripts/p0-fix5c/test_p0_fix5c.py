"""Tests for p0-fix5c (synthetic fixtures only; no real data)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROB = HERE.parent / "rob"
for p in (str(HERE), str(ROB)):
    if p not in sys.path:
        sys.path.insert(0, p)

import p0_fix5c as M  # noqa: E402
import rob_engine as E  # noqa: E402
import t9_dup_collapse as T9  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers (independent of module internals where practical)
# --------------------------------------------------------------------------- #
def _write_fixture(tmp):
    return M.make_synthetic_fixture(tmp)


def _independent_ptables(meta_path):
    """Independent re-implementation of the patient-level table rules."""
    with open(meta_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by = {}
    for r in rows:
        p = r["patient_id"].strip()
        by.setdefault(p, []).append(r)
    fitz_map = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
                "6": "VI"}
    patients = {}
    for p, rs in by.items():
        label = 1 if any(r["diagnostic"].upper() in ("BCC", "SCC", "MEL")
                         for r in rs) else 0
        bio = 1 if any(r["biopsed"].strip().lower() in ("1", "true", "yes")
                       for r in rs) else 0
        regs = {(r["region"].strip() or "missing") for r in rs}
        region = next(iter(regs)) if len(regs) == 1 else "mixed"
        fz = set()
        for r in rs:
            s = r["fitspatrick"].strip()
            if not s:
                fz.add("missing")
            elif s.upper() in ("I", "II", "III", "IV", "V", "VI"):
                fz.add(s.upper())
            else:
                try:
                    v = float(s)
                    if v == int(v) and str(int(v)) in fitz_map:
                        fz.add(fitz_map[str(int(v))])
                    else:
                        fz.add("missing")
                except ValueError:
                    fz.add("missing")
        fitz = next(iter(fz)) if len(fz) == 1 else "inconsistent"
        patients[p] = {"label": label, "biopsied": bio, "region": region,
                       "fitz": fitz}
    return patients


def _independent_scores(sroot, bb, salt):
    p = Path(sroot) / ("%s__%s__max.bin" % (bb, salt))
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        arms = {"A": {}, "A_restricted": {}, "B": {}, "C": {}}
        for row in rd:
            arms[row["arm"]][row["patient_id"]] = float(row["score"])
    return arms


def _exact_bootstrap_aucs(counts_full, labels, scores_by_part, pos_idx, neg_idx,
                          partitions):
    """Independent exact Mann-Whitney (average-rank) bootstrap per draw."""
    D = counts_full.shape[0]
    parts = np.empty((len(partitions), D), dtype=np.float64)
    y_pos = labels[pos_idx]
    y_neg = labels[neg_idx]
    assert np.all(y_pos == 1) and np.all(y_neg == 0)
    for pi, s in enumerate(partitions):
        sp = scores_by_part[s][pos_idx]
        sn = scores_by_part[s][neg_idx]
        order = np.argsort(sn, kind="mergesort")
        sn_sorted = sn[order]
        cn_all = counts_full[:, neg_idx][:, order]
        cp_all = counts_full[:, pos_idx]
        nP_d = cp_all.sum(axis=1)
        nN_d = cn_all.sum(axis=1)
        num2 = np.zeros(D, dtype=np.int64)
        for a in range(sp.size):
            lt = int(np.searchsorted(sn_sorted, sp[a], side="left"))
            eq_end = int(np.searchsorted(sn_sorted, sp[a], side="right"))
            less_cnt = cn_all[:, :lt].sum(axis=1)
            eq_cnt = cn_all[:, lt:eq_end].sum(axis=1)
            num2 += cp_all[:, a] * (2 * less_cnt + eq_cnt)
        num = num2.astype(np.float64) / 2.0
        auc = np.full(D, np.nan, dtype=np.float64)
        valid = (nP_d > 0) & (nN_d > 0)
        auc[valid] = num[valid] / (nP_d[valid] * nN_d[valid])
        parts[pi] = auc
    return parts


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_no_prespecified_wording_and_headers():
    src = (HERE / "p0_fix5c.py").read_text(encoding="utf-8").lower()
    assert "pre-specified" not in src
    assert M.POST_HEADER.startswith("POST-PROTOCOL ANALYSIS")
    assert "DEVIATIONS rows 7-8" in M.POST_HEADER
    assert "NEVER SHIPPED" not in src


def test_metadata_parse_and_patient_tables():
    csv_text = (
        "patient_id,img_id,diagnostic,biopsed,region,fitspatrick\n"
        "P1,a.png,BCC,1,FACE,2.0\n"
        "P1,b.png,NEV,0,ARM,2\n"
        "P2,c.png,ACK,0,FACE,\n"
        "P3,d.png,NEV,1,FOREARM,III\n"
        "P3,e.png,NEV,1,FOREARM,IV\n"
        "P4,f.png,SEK,0,,VI\n"
    )
    parsed = M.parse_metadata_full(csv_text)
    recs = parsed["records"]
    assert len(recs) == 6
    s = parsed["summary"]
    assert s["n_images"] == 6 and s["n_patients"] == 4
    assert s["n_positive_patients"] == 1 and s["n_negative_patients"] == 3
    assert s["n_biopsied_images"] == 3 and s["n_biopsied_patients"] == 2
    t = M.patient_level_tables(recs)
    p = t["patients"]
    assert p["P1"]["region"] == "mixed"
    assert p["P1"]["fitz"] == "II"
    assert p["P1"]["label"] == 1 and p["P1"]["biopsied"] == 1
    assert p["P2"]["fitz"] == "missing"
    assert p["P3"]["fitz"] == "inconsistent"
    assert p["P4"]["region"] == "missing"
    assert p["P4"]["fitz"] == "VI"
    # numeric mapping
    assert M.norm_fitz_raw("2.0") == "II"
    assert M.norm_fitz_raw("") == "missing"
    assert M.norm_fitz_raw("x") == "missing"


def test_score_parser_and_tamper_refusal():
    raw = ("patient_id,arm,partition,pooling,backbone,score\n"
           "P1,A,p0-split-01,max,dinov2ref,0.5\n"
           "P2,A,p0-split-01,max,dinov2ref,0.25\n"
           "P1,A_restricted,p0-split-01,max,dinov2ref,0.5\n"
           "P1,B,p0-split-01,max,dinov2ref,0.5\n"
           "P1,C,p0-split-01,max,dinov2ref,0.5\n").encode()
    gz = gzip.compress(raw)
    rec = M.parse_score_file_bytes(
        gz, backbone="dinov2ref", salt="p0-split-01", pooling="max",
        full_ids={"P1", "P2"}, restricted_ids={"P1"},
        expected_arm_counts={"A": 2, "A_restricted": 1, "B": 1, "C": 1},
        expected_rows=5)
    assert rec["arms"]["A"]["P1"] == 0.5
    # wrong coordinate
    bad = raw.replace(b"A_restricted,p0-split-01", b"A_restricted,p0-split-02")
    with pytest.raises(M.P0Error):
        M.parse_score_file_bytes(
            gzip.compress(bad), backbone="dinov2ref", salt="p0-split-01",
            pooling="max", full_ids={"P1", "P2"}, restricted_ids={"P1"},
            expected_arm_counts={"A": 2, "A_restricted": 1, "B": 1, "C": 1},
            expected_rows=5)
    with pytest.raises(M.P0Error):
        M.parse_score_file_bytes(
            gz, backbone="dinov2ref", salt="p0-split-01", pooling="max",
            full_ids={"P1", "P2"}, restricted_ids={"P1"},
            expected_arm_counts={"A": 1, "A_restricted": 1, "B": 1, "C": 1},
            expected_rows=5)
    # pin mismatch in loader
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "p0-fix1-scores"
        sdir.mkdir()
        (sdir / "dinov2ref__p0-split-01__max.bin").write_bytes(gz)
        with pytest.raises(M.P0Error):
            M.load_score_dataset(
                td, full_ids={"P1", "P2"}, restricted_ids={"P1"},
                expected_arm_counts={"A": 2, "A_restricted": 1, "B": 1,
                                     "C": 1}, expected_rows=5,
                pins={"dinov2ref__p0-split-01__max": "0" * 64},
                enforce_pins=True, backbones=("dinov2ref",),
                partitions=("p0-split-01",))
        ok = M.load_score_dataset(
            td, full_ids={"P1", "P2"}, restricted_ids={"P1"},
            expected_arm_counts={"A": 2, "A_restricted": 1, "B": 1,
                                 "C": 1}, expected_rows=5,
            pins={"dinov2ref__p0-split-01__max": hashlib.sha256(gz).hexdigest()},
            enforce_pins=True, backbones=("dinov2ref",),
            partitions=("p0-split-01",))
        assert len(ok["files"]) == 1


def test_grouped_inner_assigner_matches_engine_when_singletons():
    rng = np.random.default_rng(7)
    pids = ["P%03d" % i for i in range(60)]
    labels = [int(rng.integers(0, 2)) for _ in pids]
    comp_map = {p: p for p in pids}
    diag = []
    assign = M.make_grouped_inner_assigner(comp_map, E.assign_inner_folds, diag)
    for k in (2, 3, 4):
        got = assign(pids, labels, n_folds=k, seed=1)
        want = E.assign_inner_folds(pids, labels, n_folds=k, seed=1)
        assert got == want
    assert len(diag) == 3
    assert all(d["n_components_split_by_ungrouped_assigner"] == 0
               for d in diag)
    assert all(d["n_patients_inner_fold_changed_vs_ungrouped"] == 0
               for d in diag)


def test_grouped_inner_assigner_keeps_components_and_mixed_together():
    pids = ["P%03d" % i for i in range(30)]
    labels = [1 if i % 2 == 0 else 0 for i in range(30)]
    comp_map = {p: p for p in pids}
    # Multi-patient pure component
    for p in ("P003", "P017"):
        comp_map[p] = "P003"
    # Mixed-label component (P004 label 0, P020 label 1)
    for p in ("P004", "P020", "P021"):
        comp_map[p] = "P004"
    diag = []
    assign = M.make_grouped_inner_assigner(comp_map, E.assign_inner_folds, diag)
    out = assign(pids, labels, n_folds=4, seed=1)
    assert set(out) == set(pids)
    for comp in ({p for p in pids if comp_map[p] == "P003"},
                 {p for p in pids if comp_map[p] == "P004"}):
        folds = {out[p] for p in comp}
        assert len(folds) == 1
    d = diag[0]
    assert d["n_components_spanning_inner_folds_grouped"] == 0
    assert d["n_mixed_label_components"] >= 1
    assert d["n_multi_patient_components"] >= 2
    assert sum(d["fold_sizes"]) == len(pids)
    assert d["n_patients_inner_fold_changed_vs_ungrouped"] > 0


def test_grouped_inner_run_equals_engine_when_no_duplicates():
    with tempfile.TemporaryDirectory() as td:
        fix = _write_fixture(td)
        csv_text, _, meta_sha = T9.verify_metadata_file(
            fix["metadata_path"], enforce_pins=False)
        records = M.parse_metadata_full(csv_text)["records"]
        fpath = T9.resolve_features_file(
            input_root=td, backbone="dinov2ref")
        arr, info = T9.load_features(fpath, enforce_pins=False,
                                     backbone="dinov2ref")
        comp = M.component_map_from_groups(records, [], salt=M.SALT)
        assert comp["n_components"] == len({r["patient_id"]
                                            for r in records})
        kwargs = dict(
            backbone="dinov2ref", pooling="max",
            metadata_sha256=meta_sha, features_sha256=info["file_sha256"],
            protocol_sha256="SYN", freeze_sha256="SYN", n_boot=1,
            seed=E.PROTOCOL_BOOT_SEED, alpha=E.ALPHA, workers=1,
            deadline_ts=None, progress=None, enforce_pins=False,
            expected_dim=int(arr.shape[1]), private_scores_path=None,
            score_path=None, per_config_bootstrap=False,
            task_id=M.TASK_ID, max_iter=E.MAX_ITER)
        direct = E.run_config(arr, records, salt=M.SALT, **kwargs)
        grouped, diag = M.run_config_with_grouped_folds(
            arr, records, folds_map=comp["folds"], comp_map=comp["comp_map"],
            salt=M.SALT, **kwargs)
        assert direct["config_id"] == grouped["config_id"]
        assert direct["primary_delta_select"]["point"] == \
            grouped["primary_delta_select"]["point"]
        assert direct["secondary_deltas"]["delta_images"]["point"] == \
            grouped["secondary_deltas"]["delta_images"]["point"]
        assert direct["secondary_deltas"]["delta_train"]["point"] == \
            grouped["secondary_deltas"]["delta_train"]["point"]
        for arm in ("A", "B", "C", "A_restricted"):
            assert direct["arms"][arm]["auroc"] == \
                grouped["arms"][arm]["auroc"]
            assert [e["lambda"] for e in direct["arms"][arm]["lambda_by_fold"]] \
                == [e["lambda"] for e in grouped["arms"][arm]["lambda_by_fold"]]
        assert len(diag) == 10
        assert all(d["n_components_split_by_ungrouped_assigner"] == 0
                   and d["n_patients_inner_fold_changed_vs_ungrouped"] == 0
                   for d in diag)
        assert E.assign_inner_folds is not None
        assert E.fold_of_patient is not None


def test_collapse_label_change_directions_and_largest_component():
    records = [
        {"img_id": "a.png", "patient_id": "P_neg", "label": 0,
         "biopsied": 0},
        {"img_id": "b.png", "patient_id": "P_pos", "label": 1,
         "biopsied": 1},
        {"img_id": "c.png", "patient_id": "P_pos", "label": 0,
         "biopsied": 1},
        {"img_id": "d.png", "patient_id": "P_other", "label": 0,
         "biopsied": 0},
    ]
    shas = ["s0", "s0", "s1", "s0"]
    phashes = [0, 0, 1 << 20, 0]
    exact = T9.exact_groups_from_shas(shas)
    pairs = [(0, 1, 0), (0, 3, 0), (1, 3, 0)]
    tps = {6: pairs, 8: pairs, 10: pairs}
    audit = M.collapse_audit(records, shas, phashes, exact, tps, (6, 8, 10))
    t = audit["by_threshold"]["8"]
    assert t["largest_component_size"] == 3
    assert t["n_positive_to_negative"] == 1
    assert t["n_negative_to_positive"] == 0
    assert t["n_patients_label_changed"] == 1
    assert t["n_patients_dropped"] == 1
    assert t["changed_patients"][0]["patient_id"] == "P_pos"
    assert t["changed_patients"][0]["direction"] == "positive_to_negative"
    # t8 cross-patient grouping on this example
    t8 = M.t8_cross_patient_groups(records, shas, phashes, exact, pairs)
    assert t8["n_groups_crossing_patients"] == 1
    g = t8["groups"][0]
    assert g["n_images"] == 3 and g["n_patients"] == 3
    assert g["n_pairs"] == 3
    assert all(p["hamming"] == 0 for p in g["pairs"])
    assert "P_pos" in g["patient_ids"]


def test_full_pipeline_results_equal_source_computation_full_precision():
    with tempfile.TemporaryDirectory() as td:
        fix = _write_fixture(td)
        out_dir = Path(td) / "synthetic_out"
        D = 30
        M.run_vm(out_dir, "local-synthetic", 1,
                 kernel_title="local-synthetic", input_root=td, gate=None,
                 synthetic=True, enforce_pins=False, wall_cap_s=1800.0,
                 cap_total_s=1800.0, workers=1, phash_workers=1,
                 score_pins=None, proto_expected=None, boot_draws=D,
                 boot_seed=M.BOOT_SEED, resume=False)
        val = M.validate_vm_outputs(out_dir, expect_cells=12)
        assert val["ok"], val["checks"]
        # verify_pulled on this synthetic out dir (as out/ inside a parent)
        pr = Path(td) / "pulled"
        (pr).mkdir()
        import shutil
        shutil.copytree(out_dir, pr / "out")
        vp = M.verify_pulled(pr, expect_cells=12)
        assert vp["status"] == "OK", vp["problems"]

        # ---------------- subgroup independent recomputation ----
        sub = json.loads((out_dir / "subgroups_vm.json").read_text())
        patients = _independent_ptables(fix["metadata_path"])
        canon = sorted(patients)
        n = len(canon)
        labels = np.array([patients[p]["label"] for p in canon])
        panel = np.array([patients[p]["biopsied"] == 1 for p in canon])
        regions = [patients[p]["region"] for p in canon]
        fitz = [patients[p]["fitz"] for p in canon]
        partitions = list(M.PARTITIONS)
        A_scores = {}
        AR_scores = {}
        for bb in M.BACKBONES:
            A_scores[bb] = {}
            AR_scores[bb] = {}
            for s in partitions:
                arms = _independent_scores(td + "/p0-fix1-scores", bb, s)
                a = np.array([arms["A"][p] for p in canon])
                ar = np.full(n, np.nan)
                for i, p in enumerate(canon):
                    if patients[p]["biopsied"] == 1:
                        assert arms["A_restricted"][p] == arms["A"][p]
                        ar[i] = arms["A_restricted"][p]
                A_scores[bb][s] = a
                AR_scores[bb][s] = ar
        rng = np.random.default_rng(M.BOOT_SEED)
        counts_full = np.zeros((D, n), dtype=np.int64)
        for d in range(D):
            idx = rng.integers(0, n, size=n)
            counts_full[d] = np.bincount(idx, minlength=n)

        def check_cell(mask, scores_by_bb, blk):
            idx = np.flatnonzero(mask)
            y = labels[idx]
            assert blk["n_pos"] == int((y == 1).sum())
            assert blk["n_neg"] == int((y == 0).sum())
            assert blk["n_patients"] == len(idx)
            pos_idx = idx[y == 1]
            neg_idx = idx[y == 0]
            for bb in M.BACKBONES:
                e = blk["by_backbone"][bb]
                if len(pos_idx) == 0 or len(neg_idx) == 0:
                    assert e["auroc"] is None and e["ci"] is None
                    continue
                for s in partitions:
                    sc = scores_by_bb[bb][s][idx]
                    v = float(E.auroc(y, sc))
                    assert repr(v) == repr(float(e["per_partition"][s]))
                mean_point = float(np.mean(
                    [float(e["per_partition"][s]) for s in partitions]))
                assert repr(mean_point) == repr(float(e["auroc"]))
                parts = _exact_bootstrap_aucs(
                    counts_full, labels, scores_by_bb[bb], pos_idx, neg_idx,
                    partitions)
                nP = counts_full[:, pos_idx].sum(axis=1)
                nN = counts_full[:, neg_idx].sum(axis=1)
                valid = (nP > 0) & (nN > 0)
                mean_draws = np.mean(parts, axis=0)
                vals = mean_draws[valid]
                assert int(e["n_used"]) == int(vals.size)
                assert int(e["n_dropped"]) == int(D - vals.size)
                if vals.size:
                    ci = [float(np.percentile(vals, 2.5)),
                          float(np.percentile(vals, 97.5))]
                    assert repr(ci[0]) == repr(float(e["ci"][0]))
                    assert repr(ci[1]) == repr(float(e["ci"][1]))

        for arm, sb in (("A", A_scores), ("A_restricted", AR_scores)):
            tb = sub["tables"]["region_auroc"][arm]
            arm_mask = np.ones(n, dtype=bool) if arm == "A" else panel
            vals = sorted({regions[i] for i in range(n) if arm_mask[i]})
            counts = {}
            for r in vals:
                m = arm_mask & np.array([x == r for x in regions])
                counts[r] = (int(((labels == 1) & m).sum()),
                             int(((labels == 0) & m).sum()))
            kept = [r for r in vals if counts[r][0] >= 10
                    and counts[r][1] >= 10]
            collapsed = [r for r in vals if r not in kept]
            assert tb["kept_regions"] == kept
            assert tb["collapsed_regions"] == collapsed
            kept_union = np.zeros(n, dtype=bool)
            for r in kept:
                m = arm_mask & np.array([x == r for x in regions])
                kept_union |= m
                check_cell(m, sb, tb["cells"][r])
            check_cell(arm_mask & ~kept_union, sb, tb["cells"]["other"])
        fb = sub["tables"]["fitzpatrick_auroc_biopsied_cohort"]
        cats = [c for c in M.FITZ_ORDER if any(
            panel[i] and fitz[i] == c for i in range(n))]
        assert fb["categories_with_patients"] == cats
        assert fb["categories_in_order"] == list(M.FITZ_ORDER)
        for arm, sb in (("A_restricted", AR_scores),
                        ("A_biopsied_cohort", A_scores)):
            for c in M.FITZ_ORDER:
                m = panel & np.array([x == c for x in fitz])
                check_cell(m, sb, fb["arms"][arm]["cells"][c])
        # negative composition table
        neg = [p for p in canon if patients[p]["label"] == 0]
        removed = [p for p in neg if patients[p]["biopsied"] == 0]
        retained = [p for p in neg if patients[p]["biopsied"] == 1]
        pos_of = {p: i for i, p in enumerate(canon)}
        pmean = {bb: {p: float(np.mean(
            [A_scores[bb][s][pos_of[p]] for s in partitions]))
            for p in canon} for bb in M.BACKBONES}
        nt = sub["tables"]["region_negative_composition"]["regions"]
        for r in sorted({patients[p]["region"] for p in canon} | {"all"}):
            if r == "all":
                rm, rt = removed, retained
            else:
                rm = [p for p in removed if patients[p]["region"] == r]
                rt = [p for p in retained if patients[p]["region"] == r]
            row = nt[r]
            assert row["n_removed"] == len(rm)
            assert row["n_retained"] == len(rt)
            for bb in M.BACKBONES:
                em = (float(np.mean([pmean[bb][p] for p in rm]))
                      if rm else None)
                er = (float(np.mean([pmean[bb][p] for p in rt]))
                      if rt else None)
                got = row["mean_arm_A_score"][bb]
                assert repr(got["removed"]) == repr(em) if em is not None \
                    else got["removed"] is None
                assert repr(got["retained"]) == repr(er) if er is not None \
                    else got["retained"] is None

        # ---------------- duplicate cell independent recomputation ----
        dup = json.loads((out_dir / "dup_inner_grouped_vm.json").read_text())
        csv_text, _, meta_sha = T9.verify_metadata_file(
            fix["metadata_path"], enforce_pins=False)
        records = M.parse_metadata_full(csv_text)["records"]
        mirror = Path(td) / "wed4-b3-pad20-mirror"
        ipaths = T9.discover_image_files(str(mirror),
                                         exclude_path=fix["metadata_path"])
        paths_by_row, _ = T9.join_images_to_metadata(records, ipaths)
        hashed = T9.hash_images(paths_by_row, workers=1)
        shas = [h[0] for h in hashed]
        phashes = [int(h[1]) for h in hashed]
        _, tps = T9.near_pairs_by_threshold(phashes, M.ALL_THRESHOLDS)
        exact = T9.exact_groups_from_shas(shas)
        near8 = T9.connected_groups(len(records), tps[8])
        comp8 = M.component_map_from_groups(records, near8, salt=M.SALT)
        fpath = T9.resolve_features_file(input_root=td, backbone="dinov2ref")
        arr, info = T9.load_features(fpath, enforce_pins=False,
                                     backbone="dinov2ref")
        cid = "group_aware_innergrouped__dinov2ref__t8__max"
        res, diag = M.run_config_with_grouped_folds(
            arr, records, folds_map=comp8["folds"], comp_map=comp8["comp_map"],
            salt=M.SALT, backbone="dinov2ref", pooling="max",
            metadata_sha256=meta_sha, features_sha256=info["file_sha256"],
            protocol_sha256="SYNTHETIC_PROTOCOL_SHA",
            freeze_sha256="SYNTHETIC_FREEZE_SHA", n_boot=1,
            seed=E.PROTOCOL_BOOT_SEED, alpha=E.ALPHA, workers=1,
            deadline_ts=None, progress=None, enforce_pins=False,
            expected_dim=int(arr.shape[1]), private_scores_path=None,
            score_path=None, per_config_bootstrap=False,
            task_id=M.TASK_ID, max_iter=E.MAX_ITER)
        cell = json.loads((out_dir / "dup_inner_grouped_cells" /
                           (cid + ".json")).read_text())
        for arm in ("A", "B", "C", "A_restricted"):
            assert repr(cell["arms"][arm]["auroc"]) == repr(
                float(res["arms"][arm]["auroc"]))
            assert cell["arms"][arm]["lambda_by_fold"] == [
                float(e["lambda"]) for e in res["arms"][arm]["lambda_by_fold"]]
            assert repr(cell["arms"][arm]["sensitivity"]) == repr(
                float(res["arms"][arm]["sensitivity_at_spec_0_90"][
                    "sensitivity"]))
        assert repr(cell["primary_delta_select"]["point"]) == repr(
            float(res["primary_delta_select"]["point"]))
        assert repr(cell["secondary_deltas"]["delta_images"]["point"]) == repr(
            float(res["secondary_deltas"]["delta_images"]["point"]))
        assert repr(cell["secondary_deltas"]["delta_train"]["point"]) == repr(
            float(res["secondary_deltas"]["delta_train"]["point"]))
        assert cell["inner_grouped_cv"]["n_calls"] == len(diag)
        assert cell["inner_grouped_cv"][
            "n_components_split_by_ungrouped_assigner"] == sum(
                d["n_components_split_by_ungrouped_assigner"] for d in diag)
        assert cell["inner_grouped_cv"][
            "n_patients_inner_fold_changed_vs_ungrouped"] == sum(
                d["n_patients_inner_fold_changed_vs_ungrouped"] for d in diag)

        # ---------------- collapse audit independent recomputation --------
        col = json.loads((out_dir / "collapse_audit_vm.json").read_text())
        for thr in M.ALL_THRESHOLDS:
            plan = T9.compute_collapse(
                records, shas, phashes, near_pair_list=tps[thr],
                exact_groups_list=exact, representative_rule="min_img_id")
            before = T9.patient_labels_of(records, list(range(len(records))))
            after = T9.patient_labels_of(records, plan["kept_rows"])
            changed = []
            p2n = 0
            n2p = 0
            for p in sorted(after):
                b, a = int(before[p]), int(after[p])
                if a != b:
                    if b == 1 and a == 0:
                        p2n += 1
                        d = "positive_to_negative"
                    else:
                        n2p += 1
                        d = "negative_to_positive"
                    changed.append({"patient_id": p, "label_pre": b,
                                    "label_post": a, "direction": d})
            t = col["by_threshold"][str(thr)]
            assert t["changed_patients"] == changed
            assert t["n_patients_label_changed"] == len(changed)
            assert t["n_positive_to_negative"] == p2n
            assert t["n_negative_to_positive"] == n2p
            sizes = Counter(len(g) for g in plan["collapse_groups"])
            assert t["largest_component_size"] == max(sizes)
            assert t["collapse_group_size_distribution"] == {
                str(k): int(v) for k, v in sorted(sizes.items())}
            assert t["n_images_after"] == len(plan["kept_rows"])

        # ---------------- t8 cross-patient groups independent -------------
        t8 = json.loads((out_dir / "t8_cross_patient_groups.json").read_text())
        plan8 = T9.compute_collapse(
            records, shas, phashes, near_pair_list=tps[8],
            exact_groups_list=exact, representative_rule="min_img_id")
        cross = []
        for g in plan8["collapse_groups"]:
            pats = sorted({records[i]["patient_id"] for i in g})
            if len(pats) > 1:
                cross.append((sorted(g, key=lambda i: records[i]["img_id"]),
                              pats))
        assert t8["n_groups_crossing_patients"] == len(cross)
        assert len(t8["groups"]) == len(cross)
        for g_out, (idxs, pats) in zip(t8["groups"], cross):
            assert g_out["patient_ids"] == pats
            assert [x["img_id"] for x in g_out["images"]] == [
                records[i]["img_id"] for i in idxs]
            exp_pairs = []
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ia, ib = idxs[a], idxs[b]
                    exp_pairs.append({
                        "img_a": records[ia]["img_id"],
                        "img_b": records[ib]["img_id"],
                        "hamming": int(T9.hamming64(phashes[ia], phashes[ib])),
                        "exact_sha_equal": bool(shas[ia] == shas[ib]),
                    })
            assert g_out["pairs"] == exp_pairs


def test_emit_kernel_checks_and_refusals():
    with tempfile.TemporaryDirectory() as td:
        rec = M.emit_kernel(td, "medcv-fix5c-test", 1)
        assert rec["status"] == "EMITTED"
        assert rec["checks"]["ok"] is True
        assert rec["checks"]["token_scan_zero"] is True
        assert rec["metadata"]["is_private"] is True
        assert rec["metadata"]["enable_gpu"] is False
        assert rec["metadata"]["enable_tpu"] is False
        assert rec["metadata"]["enable_internet"] is False
        assert rec["metadata"]["dataset_sources"] == M.DATASET_SOURCES
        main_txt = (Path(td) / "kernel" / "main.py").read_text()
        assert M.POST_HEADER in main_txt
        assert "p0-fix5c" in main_txt
        assert "score_pins" in main_txt
        # tampered t9 copy is refused
        bad_t9 = Path(td) / "t9_bad.py"
        bad_t9.write_text((M.MEDCV / M.T9_REL).read_text() + "\n# tamper\n")
        with pytest.raises(M.P0Error):
            M.emit_kernel(Path(td) / "emit_bad", "medcv-fix5c-test2", 1,
                          t9_path=str(bad_t9))
        assert not (Path(td) / "emit_bad" / "kernel" / "main.py").exists()


def test_token_scan_zero_on_module():
    scan = M.token_shape_scan_paths([str(HERE / "p0_fix5c.py")])
    assert scan["credential_hits"] == 0
    assert scan["token_files_opened"] is False


def test_real_final_outputs_verify_if_present():
    out = M.DEFAULT_OUT
    if not (out / "out" / "subgroups.json").is_file():
        pytest.skip("real final outputs not present")
    v = M.verify_final(out)
    assert v["status"] == "OK", v["checks"]
    assert v["subgroups_mean_recompute_max_abs_diff"] == 0.0
    assert v["dup_diff_recompute_max_abs"] == 0.0
