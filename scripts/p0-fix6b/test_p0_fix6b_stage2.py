"""Tests for p0-fix6b stage 2 (independent recheck of p0-fix6a).

Run: PYTHONDONTWRITEBYTECODE=1 ../.venv-p2/bin/python -m pytest \
     scripts/paper0/p0-fix6b/test_p0_fix6b_stage2.py -p no:cacheprovider -v
"""

import hashlib
import importlib.util
import json
import os
import re

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RUN = os.path.join(PROJECT, "runs", "paper0", "p0-fix6b")
NPZ = os.path.join(PROJECT, "runs", "paper0", "p0-fix6a", "out",
                   "fix6a_scores.npz")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vm2 = _load("vm_recheck_stage2_p0fix6b",
            os.path.join(HERE, "vm_recheck_stage2.py"))
drv2 = _load("drv2_p0fix6b",
             os.path.join(HERE, "p0_fix6b_stage2.py"))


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
    rng = np.random.default_rng(3)
    for trial in range(15):
        n = int(rng.integers(5, 50))
        s = np.round(rng.random(n), 1 if trial % 2 else 12)
        y = rng.random(n) < 0.4
        if y.all() or (~y).all():
            y[0] = False
            y[-1] = True
        assert vm2.auroc_rank(s, y) == pytest.approx(brute_auc(s, y),
                                                    abs=1e-15)


def test_draws_auc_matches_bruteforce_with_ties_and_masks():
    rng = np.random.default_rng(5)
    n, D = 36, 20
    idx = rng.integers(0, n, size=(D, n))
    C = np.zeros((D, n))
    for d in range(D):
        for i in idx[d]:
            C[d, i] += 1
    s = np.round(rng.random(n), 1)
    pos = rng.random(n) < 0.35
    neg = (~pos) & (rng.random(n) < 0.7)
    prep = vm2.prep_scores(s)
    auc = vm2.draws_auc(prep, C, pos, neg)
    for d in range(D):
        sd = s[idx[d]]
        p = sd[pos[idx[d]]]
        q = sd[neg[idx[d]]]
        if len(p) == 0 or len(q) == 0:
            assert np.isnan(auc[d])
        else:
            exp = ((p[:, None] > q[None, :]).sum()
                   + 0.5 * (p[:, None] == q[None, :]).sum()) / (len(p)
                                                                 * len(q))
            assert abs(auc[d] - exp) < 1e-15


def test_bootstrap_spec_deterministic():
    n, nboot, seed = 6, 4, 777
    C = vm2.build_bootstrap_counts(n, nboot, seed)
    rng = np.random.default_rng(seed)
    ref = np.zeros((nboot, n))
    for d in range(nboot):
        iv = rng.integers(0, n, size=n)
        for i in iv:
            ref[d, i] += 1
    assert np.array_equal(C, ref)
    assert np.all(C.sum(axis=1) == n)


def test_sampler_seed_rule_and_fisher_yates():
    salt, fold, draw = "p0-split-03", 2, 7
    cands = ["PAT_%d" % i for i in range(20, 60)]
    k = 9
    drawn, seed = vm2._draw_negative_patients(salt, fold, draw, cands, k)
    exp_seed = int(hashlib.sha256(
        ("p0-fix6a|%s|%d|%d" % (salt, fold, draw)).encode()).hexdigest()[:8],
        16)
    assert seed == exp_seed
    rng = np.random.default_rng(exp_seed)
    arr = list(cands)
    m = len(arr)
    for i in range(k):
        j = int(rng.integers(i, m))
        arr[i], arr[j] = arr[j], arr[i]
    assert drawn == arr[:k]
    assert len(set(drawn)) == k
    assert set(drawn) <= set(cands)


def test_npz_draw_seeds_follow_published_rule():
    z = np.load(NPZ, allow_pickle=False)
    seeds = z["draw_seeds"]
    salts = [str(x) for x in z["partitions"]]
    assert seeds.shape == (10, 5, 10)
    for pi, salt in enumerate(salts):
        for fold in range(5):
            for k in range(10):
                exp = int(hashlib.sha256(
                    ("p0-fix6a|%s|%d|%d" % (salt, fold, k)).encode()
                ).hexdigest()[:8], 16)
                assert int(seeds[pi, fold, k]) == exp


def test_npz_structure_label_free():
    z = np.load(NPZ, allow_pickle=False)
    assert set(z.files) == {"header", "task", "patient_ids", "cells",
                            "partitions", "scores_S", "scores_A",
                            "scores_C", "draw_seeds", "n_draws"}
    pids = [str(p) for p in z["patient_ids"]]
    assert pids == sorted(pids) and len(pids) == 1373
    assert z["scores_S"].shape == (6, 10, 10, 1373)
    assert z["scores_A"].shape == (6, 10, 1373)
    assert z["scores_C"].shape == (6, 10, 1373)
    assert int(z["n_draws"]) == 10
    assert [str(c) for c in z["partitions"]] == \
        ["p0-split-%02d" % i for i in range(1, 11)]
    for arr in ("scores_S", "scores_A", "scores_C"):
        a = z[arr]
        assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0


def test_items_flag_and_summary():
    it = drv2.Items()
    it.num("6a-est", "c", "a.point", 1.0, 1.0 + 5e-7)
    it.num("6a-est", "c", "b.point", 1.0, 1.0 + 2e-6)
    it.integer("6a-est", "c", "n", 5000, 5000)
    it.flag("6a-holdout", "c", "f", True, True)
    it.info("6a-checks", "c", "i", 1)
    st = [r["status"] for r in it.rows]
    assert st == ["PASS", "FAIL", "PASS", "PASS", "INFO"]
    s = drv2.summarize(it.rows)
    assert s["PASS"] == 3 and s["FAIL"] == 1 and s["INFO"] == 1


@pytest.mark.skipif(not os.path.exists(os.path.join(
    RUN, "kernel_stage2", "main.py")), reason="stage 2 kernel not built yet")
def test_stage2_embedded_pins_and_manifest():
    txt = open(os.path.join(RUN, "kernel_stage2", "main.py"),
               encoding="utf-8").read()
    m = re.search(r"EMBEDDED = _json\.loads\((.*)\)\n", txt)
    emb = json.loads(eval(m.group(1)))  # noqa: S307
    assert len(emb["pins"]["score_files"]) == 120
    assert emb["pins"]["fix6a_npz"]["sha256"] == drv2.FIX6A_SCORES_SHA
    man = json.load(open(os.path.join(RUN, "out", "stage2_manifest.json")))
    for rel, sha in man["files"].items():
        assert drv2.sha256_file(os.path.join(RUN, rel)) == sha


@pytest.mark.skipif(not os.path.exists(os.path.join(
    RUN, "out", "recheck_stage2.json")), reason="stage 2 finalize not run")
def test_recheck_stage2_numbers_equal_source_computation():
    rc = json.load(open(os.path.join(RUN, "out", "recheck_stage2.json")))
    rows = rc["items"]
    for r in rows:
        if r["status"] == "INFO":
            continue
        if isinstance(r["theirs"], (int, float)) and isinstance(
                r["yours"], (int, float)) and not isinstance(
                r["theirs"], bool):
            d = abs(float(r["theirs"]) - float(r["yours"]))
            assert r["abs_diff"] == d
            assert r["status"] == ("PASS" if d <= r["tol"] else "FAIL")
        else:
            assert r["status"] in ("PASS", "FAIL")
    assert drv2.summarize(rows) == rc["summary"]
    # FAIL rows sorted first
    seen_nonfail = False
    for r in rows:
        if r["status"] == "FAIL":
            assert not seen_nonfail
        else:
            seen_nonfail = True
    # required counts: 6 cells x 15 estimands x 15 values = 1350 est rows
    est = [r for r in rows if r["section"] == "6a-est"]
    assert len(est) == 6 * 15 * 15
    ppd = [r for r in rows if r["section"] == "6a-ppd"]
    assert len(ppd) == 6 * 4 * 10 * 10
    # re-derive a sample of "yours" values from the pulled VM result
    vm_path = None
    pulled = os.path.join(RUN, "pulled_stage2")
    for dp, _dn, fns in os.walk(pulled):
        if "vm_result_stage2.json" in fns:
            vm_path = os.path.join(dp, "vm_result_stage2.json")
    assert vm_path
    vm = json.load(open(vm_path))
    for r in est:
        if r["name"].endswith(".point"):
            name = r["name"].rsplit(".point", 1)[0]
            assert r["yours"] == vm["item2"]["cells"][r["cell"]][
                "estimands"][name]["point"]
        elif r["name"].endswith(".ci_lo"):
            name = r["name"].rsplit(".ci_lo", 1)[0]
            assert r["yours"] == vm["item2"]["cells"][r["cell"]][
                "estimands"][name]["ci"][0]
    for r in ppd:
        name, rest = r["name"].split(".p0-split-")
        salt = "p0-split-" + rest[:2]
        k = int(rest.split("draw")[1])
        assert r["yours"] == vm["item2"]["cells"][r["cell"]][
            "per_partition_per_draw_point"][salt][name][str(k)]


@pytest.mark.skipif(not os.path.exists(os.path.join(
    RUN, "out", "recheck_stage2.json")), reason="stage 2 finalize not run")
def test_recheck_stage2_md_renders_fails_first():
    rc = json.load(open(os.path.join(RUN, "out", "recheck_stage2.json")))
    md = drv2.render_md(rc)
    assert md.startswith("# p0-fix6b STAGE 2 recheck")
    assert md.index("## FAIL items first") < md.index("## Summary")
