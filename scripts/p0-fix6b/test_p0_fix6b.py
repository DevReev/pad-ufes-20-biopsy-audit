"""Tests for p0-fix6b (independent recheck of fix5a/fix5c, stage 1).

Run: PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python -m pytest \
     scripts/paper0/p0-fix6b/test_p0_fix6b.py -p no:cacheprovider -v
"""

import importlib.util
import json
import os
import re

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RUN = os.path.join(PROJECT, "runs", "paper0", "p0-fix6b")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vm = _load("vm_recheck_p0fix6b", os.path.join(HERE, "vm_recheck.py"))
drv = _load("drv_p0fix6b", os.path.join(HERE, "p0_fix6b.py"))


def brute_auc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    p = s[y]
    q = s[~y]
    if len(p) == 0 or len(q) == 0:
        return None
    gt = (p[:, None] > q[None, :]).sum()
    eq = (p[:, None] == q[None, :]).sum()
    return (gt + 0.5 * eq) / (len(p) * len(q))


def test_auroc_rank_matches_bruteforce_with_ties():
    rng = np.random.default_rng(7)
    for trial in range(20):
        n = int(rng.integers(5, 60))
        s = np.round(rng.random(n), 1 if trial % 2 else 12)
        y = rng.random(n) < 0.4
        if y.all() or (~y).all():
            y[0] = False
            y[-1] = True
        assert vm.auroc_rank(s, y) == pytest.approx(brute_auc(s, y),
                                                    abs=1e-15)


def test_auroc_rank_single_class_none():
    assert vm.auroc_rank([0.1, 0.2], [True, True]) is None
    assert vm.auroc_rank([0.1, 0.2], [False, False]) is None


def test_draws_auc_matches_bruteforce_with_ties_and_masks():
    rng = np.random.default_rng(11)
    n, D = 40, 25
    idx = rng.integers(0, n, size=(D, n))
    C = np.zeros((D, n))
    for d in range(D):
        for i in idx[d]:
            C[d, i] += 1
    s = np.round(rng.random(n), 1)  # many ties
    pos = rng.random(n) < 0.35
    neg = (~pos) & (rng.random(n) < 0.7)
    prep = vm.prep_scores(s)
    auc, P, N = vm.draws_auc(prep, C, pos, neg)
    for d in range(D):
        sd = s[idx[d]]
        yd = pos[idx[d]]
        nd = neg[idx[d]]
        p = sd[yd]
        q = sd[nd]
        if len(p) == 0 or len(q) == 0:
            assert np.isnan(auc[d])
        else:
            exp = ((p[:, None] > q[None, :]).sum()
                   + 0.5 * (p[:, None] == q[None, :]).sum()) / (len(p) * len(q))
            assert abs(auc[d] - exp) < 1e-15


def test_bootstrap_spec_deterministic_and_shared():
    n, nboot, seed = 8, 5, 12345
    C = vm.build_bootstrap_counts(n, nboot, seed)
    rng = np.random.default_rng(seed)
    ref = np.zeros((nboot, n))
    for d in range(nboot):
        iv = rng.integers(0, n, size=n)
        for i in iv:
            ref[d, i] += 1
    assert np.array_equal(C, ref)
    assert np.all(C.sum(axis=1) == n)


def test_combine_draws_drop_rule():
    nboot = 4
    pp = {
        "s1": np.array([0.6, np.nan, 0.7, 0.8]),
        "s2": np.array([0.8, 0.9, np.nan, 0.8]),
    }
    vals, ci, n_used, n_dropped = vm.combine_draws(pp, nboot)
    assert n_used == 2 and n_dropped == 2
    assert list(vals) == [0.7, 0.8]
    assert ci == [float(np.percentile([0.7, 0.8], 2.5)),
                  float(np.percentile([0.7, 0.8], 97.5))]


def test_metadata_helpers():
    assert vm._map_fitz("I") == "I"
    assert vm._map_fitz(" ii ") == "II"
    assert vm._map_fitz("3") == "III"
    assert vm._map_fitz("2.0") == "II"
    assert vm._map_fitz("") == "missing"
    assert vm._map_fitz("abc") == "missing"
    assert vm._map_fitz("7") == "missing"
    for t in ("true", "1", "YES", "t", "1.0"):
        assert vm._parse_bool(t) is True
    for f in ("false", "0", "no", "N", "0.0"):
        assert vm._parse_bool(f) is False
    with pytest.raises(RuntimeError):
        vm._parse_bool("maybe")


def test_items_classify_and_summarise():
    it = drv.Items()
    it.num("4.1", "c", "a.point", 1.0, 1.0 + 5e-7)
    it.num("4.1", "c", "b.point", 1.0, 1.0 + 2e-6)
    it.integer("4.3", "c", "n", 5000, 4999)
    it.new("4.1", "c", "new.ci", 0.3)
    it.info("4.5", "c", "info", False)
    st = [r["status"] for r in it.rows]
    assert st == ["PASS", "FAIL", "FAIL", "NEW", "INFO"]
    s = drv.summarize(it.rows)
    assert s["PASS"] == 1 and s["FAIL"] == 2 and s["NEW"] == 1
    assert s["INFO"] == 1


@pytest.mark.skipif(not os.path.exists(os.path.join(RUN, "kernel",
                                                     "main.py")),
                    reason="kernel not built yet")
def test_embedded_thresholds_match_fix1_configs():
    txt = open(os.path.join(RUN, "kernel", "main.py"),
               encoding="utf-8").read()
    m = re.search(r"EMBEDDED = _json\.loads\((.*)\)\n", txt)
    assert m
    emb = json.loads(eval(m.group(1)))  # noqa: S307
    assert len(emb["pins"]["score_files"]) == 180
    assert len(emb["thresholds"]) == 6
    for bb in drv.BACKBONES:
        d = drv.FIX1_DIRS[bb]
        for pool in drv.POOLINGS:
            cell = "%s__%s" % (bb, pool)
            for salt in drv.SALTS:
                cfg = json.load(open(os.path.join(
                    PROJECT, "runs", "paper0", d, "out",
                    "%s__%s__%s.json" % (bb, salt, pool))))
                for arm in ("A", "A_restricted"):
                    tbl = sorted(cfg["arms"][arm]["sensitivity_at_spec_0_90"][
                        "threshold_by_fold"], key=lambda r: r["fold"])
                    exp = [r["threshold"] for r in tbl]
                    assert emb["thresholds"][cell][salt][arm] == exp
    # stage manifest hashes match the generated files bitwise
    man = json.load(open(os.path.join(RUN, "out", "stage_manifest.json")))
    for rel, sha in man["files"].items():
        assert drv.sha256_file(os.path.join(RUN, rel)) == sha
    for name, sha in man["staged_score_files_sha256"].items():
        assert sha == emb["pins"]["score_files"][name]


@pytest.mark.skipif(not os.path.exists(os.path.join(RUN, "out",
                                                     "recheck.json")),
                    reason="finalize not run yet")
def test_recheck_json_numbers_equal_source_computation():
    rc = json.load(open(os.path.join(RUN, "out", "recheck.json")))
    rows = rc["items"]
    # every numeric row: abs_diff == |theirs - yours|, status recomputed
    for r in rows:
        if r["status"] == "NEW":
            assert r["theirs"] is None
            assert r["yours"] is not None
            continue
        if r["status"] == "INFO":
            continue
        if isinstance(r["theirs"], (int, float)) and isinstance(
                r["yours"], (int, float)):
            d = abs(float(r["theirs"]) - float(r["yours"]))
            assert r["abs_diff"] == d
            assert r["status"] == ("PASS" if d <= r["tol"] else "FAIL")
        else:
            assert r["status"] in ("PASS", "FAIL")
    # summary counts recomputed
    s = drv.summarize(rows)
    assert s == rc["summary"]
    # FAIL rows sorted first
    seen_nonfail = False
    for r in rows:
        if r["status"] == "FAIL":
            assert not seen_nonfail
        else:
            seen_nonfail = True
    # every "yours" numeric value re-derived from the pulled VM result
    vm_path = None
    pulled = os.path.join(RUN, "pulled")
    for dp, _dn, fns in os.walk(pulled):
        if "vm_result.json" in fns:
            vm_path = os.path.join(dp, "vm_result.json")
    assert vm_path
    vm_res = json.load(open(vm_path))
    for r in rows:
        if r["section"] == "4.1" and r["name"].endswith(".point"):
            name = r["name"].rsplit(".point", 1)[0]
            if name in vm_res["item41"]["cells"][r["cell"]]["estimands"]:
                assert r["yours"] == vm_res["item41"]["cells"][r["cell"]][
                    "estimands"][name]["point"]
        elif r["section"] == "4.1" and ".ci_lo" in r["name"]:
            name = r["name"].rsplit(".ci_lo", 1)[0]
            if name in vm_res["item41"]["cells"][r["cell"]]["estimands"]:
                assert r["yours"] == vm_res["item41"]["cells"][r["cell"]][
                    "estimands"][name]["ci"][0]
        elif r["section"] == "4.3" and r["name"].endswith(".mean"):
            name = r["name"].rsplit(".mean", 1)[0]
            assert r["yours"] == vm_res["item43"]["cells"][r["cell"]][
                "mean_over_partitions"][name]
        elif r["section"] == "4.4" and r["name"].endswith(".auroc") \
                and r["cell"].startswith("region_"):
            arm = r["cell"][len("region_"):]
            cat, bb = r["name"].rsplit(".auroc", 1)[0].split(".")
            assert r["yours"] == vm_res["item44"]["region"][arm]["cells"][
                cat][bb]["auroc"]


@pytest.mark.skipif(not os.path.exists(os.path.join(RUN, "out",
                                                     "recheck.json")),
                    reason="finalize not run yet")
def test_recheck_md_renders_fails_first():
    rc = json.load(open(os.path.join(RUN, "out", "recheck.json")))
    md = drv.render_md(rc)
    assert md.startswith("# p0-fix6b STAGE 1 recheck")
    assert "## FAIL items first" in md
    idx_fail = md.index("## FAIL items first")
    idx_sum = md.index("## Summary")
    assert idx_fail < idx_sum
    if rc["summary"]["FAIL"]:
        assert "FAIL |" in md[idx_fail:idx_sum]
