"""p0-fix6b STAGE 2 Mac-side driver: build the VM kernel + dataset stage for
the fix6a recheck, dry-run, finalize (independent comparison of the VM
recheck numbers against runs/paper0/p0-fix6a/out/fix6a_results.json).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen;
DEVIATIONS rows 7-10).  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
No labels or metadata are read or written on the Mac.  Stage 1 files are
untouched; all stage 2 files are new.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
SLUG = "p0-fix6b"
RUN = os.path.join(PROJECT, "runs", "paper0", SLUG)
SCRIPTS = os.path.join(PROJECT, "scripts", "paper0", SLUG)
KERNEL_ID = "p0author/p0-fix6b-recheck"
DATASET_ID = "p0author/p0-fix6b-fix6a-scores"
HEADER = ("POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
          "results seen; DEVIATIONS rows 7-10)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TOL = 1e-6
SALTS = ["p0-split-%02d" % i for i in range(1, 11)]
BACKBONES = ["dinov2ref", "clip", "convnext"]
POOLINGS = ["max", "mean"]
CELLS = ["%s__%s" % (b, p) for b in BACKBONES for p in POOLINGS]
FIX1_DIRS = {"dinov2ref": "fix1-t3", "clip": "fix1-t4", "convnext": "fix1-t5"}
METADATA_SHA = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
METADATA_BYTES = 316209
FIX6A_RESULTS_SHA = "01de61e8f1c73a7946b297ec89d2f5f7f5cfbd19c2e3e1191d0999a8998da262"
FIX6A_SCORES_SHA = "0d6fa008ddeb3b6ac41546bbb15ea2d87dc43dad418f1899f524b2867f909e7d"
FIX6A_SCORES_BYTES = 7429727
FIX5A_RESULTS_SHA = "8f47dd7d1044a56f792cb2ad3518c6208f36d3521a44a61370f5c2e803cf5e04"
ESTIMANDS = [
    "auc_pos_vs_removed_A", "auc_pos_vs_removed_C", "auc_pos_vs_removed_S",
    "auroc_A_full", "auroc_A_restricted", "auroc_C_all",
    "auroc_C_restricted", "auroc_S_all", "auroc_S_restricted",
    "gap_A", "gap_C", "gap_S",
    "paired_A_minus_C", "paired_A_minus_S", "paired_S_minus_C",
]
S_ESTIMANDS = ["auc_pos_vs_removed_S", "auroc_S_all", "auroc_S_restricted",
               "gap_S"]
COUNT_KEYS = [
    "n_train_patients", "n_positive_patients", "n_negative_patients",
    "n_negative_images", "n_negative_images_non_biopsied",
    "n_negative_patients_non_biopsied",
    "share_negative_images_non_biopsied",
    "share_negative_patients_non_biopsied",
]
MASK_FLAGS = [
    "no_test_patient_in_training", "s_negative_count_equals_armC",
    "s_patient_count_equals_armC", "positive_rows_equal_armC",
    "added_rows_are_negative_patients", "drawn_from_training_negatives",
    "drawn_without_replacement",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------

def build_embedded():
    score_pins = {}
    for bb in BACKBONES:
        d = FIX1_DIRS[bb]
        for pool in POOLINGS:
            for salt in SALTS:
                src = os.path.join(PROJECT, "runs", "paper0", d, "scores",
                                   "%s__%s__%s.csv.gz" % (bb, salt, pool))
                score_pins["%s__%s__%s.bin" % (bb, salt, pool)] = \
                    sha256_file(src)
    f5a_dir = os.path.join(PROJECT, "runs", "paper0", "p0-fix5a", "out",
                           "scores")
    f5a_man = load_json(os.path.join(PROJECT, "runs", "paper0", "p0-fix5a",
                                     "out", "fix5a_manifest.json"))
    for bb in BACKBONES:
        for pool in POOLINGS:
            for salt in SALTS:
                orig = "call__%s__%s__%s.csv.gz" % (bb, salt, pool)
                src = os.path.join(f5a_dir, orig)
                sha = sha256_file(src)
                pin = f5a_man["files"].get("scores/" + orig)
                if not isinstance(pin, dict) or pin.get("sha256") != sha:
                    raise SystemExit("fix5a manifest sha mismatch " + orig)
                score_pins["call__%s__%s__%s.bin" % (bb, salt, pool)] = sha
    # fix6a npz pin: verify against fix6a manifest and local file
    npz_src = os.path.join(PROJECT, "runs", "paper0", "p0-fix6a", "out",
                           "fix6a_scores.npz")
    f6a_man = load_json(os.path.join(PROJECT, "runs", "paper0", "p0-fix6a",
                                     "out", "fix6a_manifest.json"))
    npz_sha = sha256_file(npz_src)
    npz_bytes = os.path.getsize(npz_src)
    if (npz_sha != FIX6A_SCORES_SHA or npz_bytes != FIX6A_SCORES_BYTES or
            f6a_man["files"]["fix6a_scores.npz"]["sha256"] != npz_sha or
            f6a_man["scores_sha256"] != npz_sha):
        raise SystemExit("fix6a_scores.npz pin mismatch")
    embedded = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "stage": 2,
        "pins": {
            "metadata_sha256": METADATA_SHA,
            "metadata_bytes": METADATA_BYTES,
            "fix6a_npz": {"name": "fix6a_scores.npz", "sha256": npz_sha,
                          "bytes": npz_bytes},
            "score_files": score_pins,
        },
        "constants": {
            "n_boot": 5000, "seed": 20261220, "salts": SALTS,
            "backbones": BACKBONES, "poolings": POOLINGS, "n_draws": 10,
            "seed_rule": "draw seed = int(first 8 hex of "
                         "sha256('p0-fix6a|<partition>|<fold>|<draw>'),16)",
        },
    }
    return embedded


def cmd_stage(_args):
    embedded = build_embedded()
    stage_dir = os.path.join(RUN, "stage_fix6a")
    os.makedirs(stage_dir, exist_ok=True)
    npz_src = os.path.join(PROJECT, "runs", "paper0", "p0-fix6a", "out",
                           "fix6a_scores.npz")
    npz_dst = os.path.join(stage_dir, "fix6a_scores.npz")
    shutil.copyfile(npz_src, npz_dst)
    if sha256_file(npz_dst) != embedded["pins"]["fix6a_npz"]["sha256"]:
        raise SystemExit("staged npz sha mismatch")
    dmeta = {
        "id": DATASET_ID,
        "title": "p0-fix6b-fix6a-scores",
        "subtitle": "fix6a label-free per-draw patient scores for recheck",
        "description": (
            "Paper 0 p0-fix6b stage 2 independent recheck input: "
            "fix6a_scores.npz from runs/paper0/p0-fix6a/out/ (label-free "
            "per-draw patient OOF scores: patient_ids, cells, partitions, "
            "scores_S, scores_A, scores_C, draw_seeds, n_draws; no labels). "
            "Public PAD-UFES-20 only (CC BY 4.0). " + HEADER),
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-4.0"}],
        "expectedUpdateFrequency": "not specified",
    }
    write_json(os.path.join(stage_dir, "dataset-metadata.json"), dmeta)
    kdir = os.path.join(RUN, "kernel_stage2")
    os.makedirs(kdir, exist_ok=True)
    src = open(os.path.join(SCRIPTS, "vm_recheck_stage2.py"),
               encoding="utf-8").read()
    prefix = ("# generated by scripts/paper0/p0-fix6b/p0_fix6b_stage2.py "
              "--stage; do not edit\n"
              "import json as _json\n"
              "EMBEDDED = _json.loads(%r)\n\n"
              % json.dumps(embedded, sort_keys=True))
    with open(os.path.join(kdir, "main.py"), "w", encoding="utf-8") as fh:
        fh.write(prefix + src)
    kmeta = {
        "id": KERNEL_ID,
        "title": "p0-fix6b-recheck",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "p0author/wed4-b3-pad20-mirror",
            "p0author/p0-fix1-scores",
            "p0author/p0-fix6b-scores",
            DATASET_ID,
        ],
        "kernel_sources": [],
        "competition_sources": [],
        "session_timeout_seconds": 3600,
    }
    write_json(os.path.join(kdir, "kernel-metadata.json"), kmeta)
    man = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": SLUG, "stage": 2, "kernel_id": KERNEL_ID,
        "dataset_id": DATASET_ID,
        "n_score_pins": len(embedded["pins"]["score_files"]),
        "fix6a_npz_pin": embedded["pins"]["fix6a_npz"],
        "files": {
            "kernel_stage2/main.py": sha256_file(
                os.path.join(kdir, "main.py")),
            "kernel_stage2/kernel-metadata.json": sha256_file(
                os.path.join(kdir, "kernel-metadata.json")),
            "stage_fix6a/fix6a_scores.npz": sha256_file(npz_dst),
            "stage_fix6a/dataset-metadata.json": sha256_file(
                os.path.join(stage_dir, "dataset-metadata.json")),
        },
        "source_files": {
            "fix6a_results.json": FIX6A_RESULTS_SHA,
            "fix6a_scores.npz": FIX6A_SCORES_SHA,
            "fix5a_results.json": FIX5A_RESULTS_SHA,
            "metadata_sha256": METADATA_SHA,
        },
    }
    write_json(os.path.join(RUN, "out", "stage2_manifest.json"), man)
    print(json.dumps({"stage2": "ok",
                      "main_sha256": man["files"]["kernel_stage2/main.py"],
                      "n_pins": man["n_score_pins"]}, indent=1))
    return 0


# --------------------------------------------------------------------------
# token scan
# --------------------------------------------------------------------------

def token_scan(paths, out_path):
    hits = []
    n_files = 0
    for p in paths:
        if os.path.isdir(p):
            for dp, _dn, fns in os.walk(p):
                for fn in sorted(fns):
                    fp = os.path.join(dp, fn)
                    if os.path.basename(fp) == "dataset-metadata.json":
                        continue
                    n_files += 1
                    _scan_file(fp, hits)
        elif os.path.isfile(p):
            n_files += 1
            _scan_file(p, hits)
    res = {"header": HEADER, "banner": BANNER, "stamp": STAMP,
           "n_files_scanned": n_files, "hits": hits,
           "token_files_opened": False}
    write_json(out_path, res)
    print(json.dumps({"token_scan_files": n_files, "hits": len(hits)}))
    return 0 if not hits else 1


def _scan_file(fp, hits):
    try:
        with open(fp, encoding="utf-8", errors="ignore") as fh:
            txt = fh.read()
    except OSError:
        return
    for m in re.finditer(r"[A-Za-z0-9_\-\.=]{20,}", txt):
        tok = m.group(0)
        if re.fullmatch(r"[0-9a-f]{64}", tok):
            continue
        if re.fullmatch(r"[0-9\.\-eE,+ ]+", tok):
            continue
        if re.search(r"hf_[A-Za-z0-9]{10,}", tok) or \
                re.search(r"KGAT_[A-Za-z0-9]{10,}", tok) or \
                re.search(r"ghp_[A-Za-z0-9]{10,}", tok) or \
                re.search(r"sk-[A-Za-z0-9]{10,}", tok) or \
                re.search(r"\b[0-9a-f]{40}\b", tok) or len(tok) >= 60:
            if len(tok) == 64 and re.fullmatch(r"[0-9a-f]{64}", tok):
                continue
            hits.append({"file": os.path.relpath(fp, PROJECT),
                         "length": len(tok)})


def cmd_dry_run(_args):
    kdir = os.path.join(RUN, "kernel_stage2")
    main_path = os.path.join(kdir, "main.py")
    txt = open(main_path, encoding="utf-8").read()
    compile(txt, main_path, "exec")
    m = re.search(r"EMBEDDED = _json\.loads\((.*)\)\n", txt)
    emb = json.loads(eval(m.group(1)))  # noqa: S307 (own build output)
    pins = emb["pins"]
    npz_stage = os.path.join(RUN, "stage_fix6a", "fix6a_scores.npz")
    npz_ok = (os.path.isfile(npz_stage) and
              sha256_file(npz_stage) == pins["fix6a_npz"]["sha256"] and
              os.path.getsize(npz_stage) == pins["fix6a_npz"]["bytes"])
    rec = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "stage": 2, "compiles": True,
        "n_score_pins": len(pins["score_files"]),
        "npz_stage_ok": npz_ok,
        "npz_pin": pins["fix6a_npz"],
        "metadata_sha256": pins["metadata_sha256"],
        "dataset_sources": load_json(
            os.path.join(kdir, "kernel-metadata.json"))["dataset_sources"],
        "ok": len(pins["score_files"]) == 120 and npz_ok,
    }
    write_json(os.path.join(RUN, "build_record_stage2.json"), rec)
    rc = token_scan([main_path, os.path.join(kdir, "kernel-metadata.json"),
                     os.path.join(SCRIPTS, "vm_recheck_stage2.py"),
                     os.path.join(SCRIPTS, "p0_fix6b_stage2.py"),
                     os.path.join(SCRIPTS, "test_p0_fix6b_stage2.py")],
                    os.path.join(RUN, "token_scan_stage2_prepush.json"))
    print(json.dumps(rec, indent=1))
    return 0 if rec["ok"] and rc == 0 else 1


# --------------------------------------------------------------------------
# finalize: comparison
# --------------------------------------------------------------------------

class Items:
    def __init__(self):
        self.rows = []

    def num(self, section, cell, name, theirs, yours, tol=TOL):
        if theirs is None and yours is None:
            self.rows.append({"section": section, "cell": cell, "name": name,
                              "theirs": None, "yours": None,
                              "abs_diff": 0.0, "tol": tol, "status": "PASS"})
            return
        if theirs is None or yours is None:
            self.rows.append({"section": section, "cell": cell, "name": name,
                              "theirs": theirs, "yours": yours,
                              "abs_diff": None, "tol": tol,
                              "status": "FAIL"})
            return
        d = abs(float(theirs) - float(yours))
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": theirs, "yours": yours, "abs_diff": d,
                          "tol": tol,
                          "status": "PASS" if d <= tol else "FAIL"})

    def integer(self, section, cell, name, theirs, yours):
        ok = int(theirs) == int(yours)
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": int(theirs), "yours": int(yours),
                          "abs_diff": abs(int(theirs) - int(yours)),
                          "tol": 0, "status": "PASS" if ok else "FAIL"})

    def flag(self, section, cell, name, theirs, yours):
        ok = (bool(theirs) is True and bool(yours) is True)
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": bool(theirs), "yours": bool(yours),
                          "abs_diff": 0 if ok else 1, "tol": 0,
                          "status": "PASS" if ok else "FAIL"})

    def info(self, section, cell, name, value):
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": None, "yours": value, "abs_diff": None,
                          "tol": None, "status": "INFO"})


def build_items(vm, fix6a, fix5a):
    it = Items()
    f6 = fix6a["item2_estimates"]["cells"]
    m6 = vm["item2"]["cells"]
    # ---- 6a-est: all estimands ----
    for cell in CELLS:
        te = f6[cell]["estimands"]
        me = m6[cell]["estimands"]
        for name in ESTIMANDS:
            t = te[name]
            m = me[name]
            it.num("6a-est", cell, name + ".point", t["point"], m["point"])
            it.num("6a-est", cell, name + ".ci_lo", t["ci"][0], m["ci"][0])
            it.num("6a-est", cell, name + ".ci_hi", t["ci"][1], m["ci"][1])
            it.integer("6a-est", cell, name + ".n_used", t["n_used"],
                       m["n_used"])
            it.integer("6a-est", cell, name + ".n_dropped", t["n_dropped"],
                       m["n_dropped"])
            for s in SALTS:
                it.num("6a-est", cell, name + ".pp." + s,
                       t["per_partition_point"][s],
                       m["per_partition_point"][s])
        # ---- 6a-ppd: per partition per draw points (S estimands) ----
        tppd = f6[cell]["per_partition_per_draw_point"]
        mppd = m6[cell]["per_partition_per_draw_point"]
        for s in SALTS:
            for name in S_ESTIMANDS:
                for k in range(10):
                    it.num("6a-ppd", cell, "%s.%s.draw%d" % (name, s, k),
                           tppd[s][name][str(k)], mppd[s][name][str(k)])
    # ---- 6a-counts: training counts ----
    ttc = fix6a["training_counts"]
    mtc = vm["training_counts_rebuilt"]
    # decide which S draw-count reconstruction matches split-01 (10 or 20)
    s_variant = {}
    for s in SALTS:
        d10 = 0.0
        d20 = 0.0
        for f in range(5):
            tt = ttc["by_fold"][s][str(f)]["S_mean_over_draws"]
            aa = mtc["by_fold"][s][str(f)]["S_mean_over_draws_10"]
            bb = mtc["by_fold"][s][str(f)]["S_mean_over_draws_20"]
            for k in COUNT_KEYS:
                d10 = max(d10, abs(tt[k] - aa[k]))
                d20 = max(d20, abs(tt[k] - bb[k]))
        variant = "20" if d20 < d10 else "10"
        s_variant[s] = {"variant": variant, "max_diff_10draws": d10,
                        "max_diff_20draws": d20}
        it.info("6a-counts", "all",
                "S_draws_reconstruction.%s" % s,
                {"chosen": variant, "max_diff_10draws": d10,
                 "max_diff_20draws": d20})
    for s in SALTS:
        for f in range(5):
            tt = ttc["by_fold"][s][str(f)]
            mm = mtc["by_fold"][s][str(f)]
            for arm, mkey in (("A", "A"), ("C", "C")):
                for k in COUNT_KEYS:
                    it.num("6a-counts", s, "%s.fold%d.%s" % (arm, f, k),
                           tt[arm][k], mm[mkey][k])
            skey = ("S_mean_over_draws_20"
                    if s_variant[s]["variant"] == "20"
                    else "S_mean_over_draws_10")
            for k in COUNT_KEYS:
                it.num("6a-counts", s, "S.fold%d.%s" % (f, k),
                       tt["S_mean_over_draws"][k], mm[skey][k])
    # mean over partitions
    mo = mtc["mean_over_partitions"]
    for arm, tkey, mkey in (("A", "A", "A"), ("C", "C", "C"),
                            ("S", "S",
                             "S_20_split01"
                             if s_variant[SALTS[0]]["variant"] == "20"
                             else "S_10")):
        for k in COUNT_KEYS:
            it.num("6a-counts", "all", "%s.mean_over_partitions.%s"
                   % (arm, k), ttc[tkey]["mean_over_partitions"][k],
                   mo[mkey][k])
    # S counts match Arm C (theirs and independent rebuild)
    for label, key in (("negative_patients", "n_negative_patients"),
                       ("train_patients", "n_train_patients")):
        n_true_t = 0
        for s in SALTS:
            for f in range(5):
                tt = ttc["by_fold"][s][str(f)]
                n_true_t += int(tt["S_mean_over_draws"][key]
                                == tt["C"][key])
        it.integer("6a-counts", "all",
                   "S_equals_C_%s (salt x fold, their counts)" % label,
                   50, n_true_t)
    rc = mtc["rebuild_checks"]
    it.integer("6a-counts", "all", "rebuild_S_negative_equals_C",
               50, rc["s_negative_count_equals_C"])
    it.integer("6a-counts", "all", "rebuild_S_train_equals_C",
               50, rc["s_train_patients_equals_C"])
    it.integer("6a-counts", "all", "rebuild_k_equals_training_biopsied_neg",
               500, rc["drawn_k_equals_biopsied_negatives_in_training"])
    # ---- 6a-holdout: manifest mask checks + independent rebuild ----
    chk = fix6a["checks"]
    masks = chk["arm_s_mask_checks"]
    it.flag("6a-holdout", "all", "manifest_arm_s_mask_checks_all_pass",
            chk["arm_s_mask_checks_all_pass"], True)
    it.flag("6a-holdout", "all", "manifest_s_counts_equal_armc_all_pass",
            chk["s_counts_equal_armc_all_pass"],
            rc["s_negative_count_equals_C"] == 50 and
            rc["s_train_patients_equals_C"] == 50)
    it.flag("6a-holdout", "all", "manifest_no_test_patient_all_pass",
            chk["no_test_patient_all_pass"],
            rc["drawn_all_in_training_folds"] == 500 and
            rc["drawn_all_training_negatives"] == 500 and
            rc["drawn_size_equals_k"] == 500 and
            rc["drawn_distinct"] == 500)
    for field in MASK_FLAGS:
        n_true = 0
        for s in SALTS:
            for f in range(5):
                n_true += int(bool(masks[s][str(f)][field]))
        it.integer("6a-holdout", "all",
                   "manifest_flag_true_count.%s" % field, 50, n_true)
    # fold counts covered by the manifest
    n_pf = 0
    for s in SALTS:
        for f in range(5):
            if str(f) in masks.get(s, {}):
                n_pf += 1
    it.integer("6a-holdout", "all", "manifest_salt_fold_entries", 50, n_pf)
    # independent rebuild evidence
    it.integer("6a-holdout", "all", "rebuild_drawn_size_equals_k",
               500, rc["drawn_size_equals_k"])
    it.integer("6a-holdout", "all", "rebuild_drawn_distinct",
               500, rc["drawn_distinct"])
    it.integer("6a-holdout", "all", "rebuild_drawn_all_training_negatives",
               500, rc["drawn_all_training_negatives"])
    it.integer("6a-holdout", "all", "rebuild_drawn_all_in_training_folds",
               500, rc["drawn_all_in_training_folds"])
    it.info("6a-holdout", "all", "training_row_masks_saved", False)
    it.info("6a-holdout", "all", "holdout_check_note",
            "row-level Arm S training masks are not in fix6a_scores.npz or "
            "the pulled outputs; held-out verification is from the fix6a "
            "manifest flags (all true) plus the independent rebuild, which "
            "reproduces the reported S training counts from training-fold-"
            "only candidates")
    # ---- 6a-checks ----
    vc = vm["checks"]
    it.integer("6a-checks", "all", "draw_seeds_rule_mismatches", 0,
               vc["draw_seeds_rule_mismatches"])
    it.integer("6a-checks", "all", "draw_seeds_checked", 500,
               vc["draw_seeds_checked"])
    it.num("6a-checks", "all", "score_A_crosscheck_max_abs_diff", 0.0,
           vc["score_A_crosscheck"]["max_abs_diff"], tol=1e-9)
    it.num("6a-checks", "all", "score_C_crosscheck_max_abs_diff", 0.0,
           vc["score_C_crosscheck"]["max_abs_diff"], tol=1e-9)
    it.integer("6a-checks", "all", "score_files_verified", 120,
               vm["inputs"]["score_files_verified"])
    it.flag("6a-checks", "all", "scores_finite_in_0_1",
            True, vc["scores_finite_in_0_1"])
    it.flag("6a-checks", "all", "s_scores_distinct_across_draws",
            True, all(vc["s_scores_distinct_across_draws"].values()))
    # ---- 6a-fix5aref: gap_A / gap_C against fix5a ----
    for cell in CELLS:
        f5 = fix5a["item1_c_on_all"][cell]["estimands"]
        me = m6[cell]["estimands"]
        for mine_name, their_name in (("gap_A", "delta_select_A"),
                                      ("gap_C",
                                       "delta_select_C_all_restricted")):
            t = f5[their_name]
            m = me[mine_name]
            it.num("6a-fix5aref", cell, mine_name + ".point",
                   t["point"], m["point"])
            it.num("6a-fix5aref", cell, mine_name + ".ci_lo",
                   t["ci"][0], m["ci"][0])
            it.num("6a-fix5aref", cell, mine_name + ".ci_hi",
                   t["ci"][1], m["ci"][1])
    return it.rows


def summarize(rows):
    out = {"PASS": 0, "FAIL": 0, "INFO": 0}
    max_diff = 0.0
    for r in rows:
        out[r["status"]] = out.get(r["status"], 0) + 1
        if r["status"] == "PASS" and isinstance(r["abs_diff"], (int, float)):
            max_diff = max(max_diff, float(r["abs_diff"]))
    out["max_abs_diff_pass"] = max_diff
    out["n_fail_required"] = sum(1 for r in rows if r["status"] == "FAIL")
    return out


def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    return json.dumps(v)


def render_md(comparison):
    rows = comparison["items"]
    summ = comparison["summary"]
    L = []
    L.append("# p0-fix6b STAGE 2 recheck: independent recompute of p0-fix6a "
             "estimates from its per-draw scores")
    L.append("")
    L.append("**" + HEADER + "**")
    L.append("**Tier X: " + BANNER + "**")
    L.append("**Stamp: " + STAMP + "**")
    L.append("")
    L.append("Task: `runs/tasks/p0-fix6b.md` STAGE 2. Independent "
             "implementation (`scripts/paper0/p0-fix6b/vm_recheck_stage2.py`); "
             "no code imported or copied from p0-fix6a. Tolerance "
             "`|theirs - yours| <= 1e-6`; integer counts exact; resamples "
             "from the protocol bootstrap (seed 20261220, 5,000 draws, one "
             "patient resample per draw shared across arms, partitions and "
             "Arm S draws).")
    L.append("")
    fails = [r for r in rows if r["status"] == "FAIL"]
    L.append("## FAIL items first (%d)" % len(fails))
    L.append("")
    if not fails:
        L.append("None. All compared items PASS.")
    else:
        L.append("| section | cell | item | theirs | yours | abs diff | "
                 "status |")
        L.append("|---|---|---|---:|---:|---:|---|")
        for r in fails:
            L.append("| %s | %s | %s | %s | %s | %s | FAIL |" % (
                r["section"], r["cell"], r["name"], _fmt(r["theirs"]),
                _fmt(r["yours"]), _fmt(r["abs_diff"])))
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append("| status | count |")
    L.append("|---|---:|")
    for k in ("PASS", "FAIL", "INFO"):
        L.append("| %s | %d |" % (k, summ.get(k, 0)))
    L.append("")
    L.append("All compared items: %d FAIL. Max |diff| among PASS numeric "
             "items: %r." % (summ["n_fail_required"],
                             summ["max_abs_diff_pass"]))
    L.append("")
    L.append("Sources: `runs/paper0/p0-fix6a/out/fix6a_results.json` sha256 `"
             + FIX6A_RESULTS_SHA + "`, `fix6a_scores.npz` sha256 `"
             + FIX6A_SCORES_SHA + "`; fix5a reference `runs/paper0/"
             "p0-fix5a/out/fix5a_results.json` `" + FIX5A_RESULTS_SHA + "`.")
    L.append("")
    for sec, title in [
            ("6a-est", "fix6a item 2: all 15 estimands (point, CI, "
                       "per-partition points, n_used, n_dropped)"),
            ("6a-ppd", "fix6a item 2: per-partition per-draw point values "
                       "(Arm S estimands)"),
            ("6a-counts", "fix6a training counts (A, C, S) and Arm S = "
                          "Arm C count checks"),
            ("6a-holdout", "Arm S held-out check (manifest flags + "
                           "independent draw rebuild)"),
            ("6a-checks", "sources and seeds checks"),
            ("6a-fix5aref", "fix6a gap^A / gap^C against fix5a")]:
        secs = [r for r in rows if r["section"] == sec]
        if not secs:
            continue
        L.append("## " + title)
        L.append("")
        cells = []
        for r in secs:
            if r["cell"] not in cells:
                cells.append(r["cell"])
        for cell in cells:
            cr = [r for r in secs if r["cell"] == cell]
            main = [r for r in cr if ".pp." not in r["name"]
                    and ".fold" not in r["name"] and sec != "6a-ppd"]
            extra = [r for r in cr if r not in main]
            L.append("### " + cell)
            L.append("")
            if main:
                L.append("| item | theirs | yours | abs diff | status |")
                L.append("|---|---:|---:|---:|---|")
                for r in main:
                    L.append("| %s | %s | %s | %s | %s |" % (
                        r["name"], _fmt(r["theirs"]), _fmt(r["yours"]),
                        _fmt(r["abs_diff"]), r["status"]))
                L.append("")
            if extra:
                nums = [r["abs_diff"] for r in extra
                        if isinstance(r["abs_diff"], (int, float))]
                statuses = sorted(set(r["status"] for r in extra))
                mx = max(nums) if nums else None
                L.append("Additional %d items in `recheck_stage2.json` "
                         "(per-partition / per-draw / per-fold): max |diff| "
                         "= %s, statuses = %s." % (
                             len(extra), _fmt(mx), ",".join(statuses)))
                L.append("")
    return "\n".join(L) + "\n"


def cmd_finalize(args):
    pulled = args.pulled or os.path.join(RUN, "pulled_stage2")
    vm_path = None
    for dp, _dn, fns in os.walk(pulled):
        if "vm_result_stage2.json" in fns:
            vm_path = os.path.join(dp, "vm_result_stage2.json")
    if vm_path is None:
        raise SystemExit("vm_result_stage2.json not found under " + pulled)
    vm = load_json(vm_path)
    if vm.get("status") != "OK":
        raise SystemExit("VM stage 2 status not OK: %s" % vm.get("status"))
    f6a_path = os.path.join(PROJECT, "runs", "paper0", "p0-fix6a", "out",
                            "fix6a_results.json")
    if sha256_file(f6a_path) != FIX6A_RESULTS_SHA:
        raise SystemExit("fix6a_results.json sha mismatch")
    f5a_path = os.path.join(PROJECT, "runs", "paper0", "p0-fix5a", "out",
                            "fix5a_results.json")
    if sha256_file(f5a_path) != FIX5A_RESULTS_SHA:
        raise SystemExit("fix5a_results.json sha mismatch")
    fix6a = load_json(f6a_path)
    fix5a = load_json(f5a_path)
    if vm["inputs"]["fix6a_npz_sha256"] != FIX6A_SCORES_SHA:
        raise SystemExit("VM npz sha mismatch")
    stage_man = load_json(os.path.join(RUN, "out", "stage2_manifest.json"))
    if stage_man["files"]["kernel_stage2/main.py"] != sha256_file(
            os.path.join(RUN, "kernel_stage2", "main.py")):
        raise SystemExit("kernel main.py changed since stage")
    rows = build_items(vm, fix6a, fix5a)
    fails = [r for r in rows if r["status"] == "FAIL"]
    others = [r for r in rows if r["status"] != "FAIL"]
    rows = fails + others
    summary = summarize(rows)
    comp = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "stage": 2, "tolerance": TOL,
        "sources": {
            "vm_result_stage2.json": sha256_file(vm_path),
            "fix6a_results.json": FIX6A_RESULTS_SHA,
            "fix6a_scores.npz": FIX6A_SCORES_SHA,
            "fix5a_results.json": FIX5A_RESULTS_SHA,
        },
        "summary": summary,
        "items": rows,
    }
    out_dir = os.path.join(RUN, "out")
    write_json(os.path.join(out_dir, "recheck_stage2.json"), comp)
    with open(os.path.join(out_dir, "recheck_stage2.md"), "w",
              encoding="utf-8") as fh:
        fh.write(render_md(comp))
    man = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "stage": 2,
        "files": {
            "out/recheck_stage2.json": sha256_file(
                os.path.join(out_dir, "recheck_stage2.json")),
            "out/recheck_stage2.md": sha256_file(
                os.path.join(out_dir, "recheck_stage2.md")),
            "out/stage2_manifest.json": sha256_file(
                os.path.join(out_dir, "stage2_manifest.json")),
            "kernel_stage2/main.py": stage_man["files"][
                "kernel_stage2/main.py"],
        },
        "vm_result_stage2_sha256": sha256_file(vm_path),
        "source_files": comp["sources"],
        "summary": summary,
    }
    write_json(os.path.join(out_dir, "manifest_stage2.json"), man)
    print(json.dumps({"summary": summary}, indent=1))
    return 0


def cmd_token_scan(args):
    paths = [os.path.join(SCRIPTS, "vm_recheck_stage2.py"),
             os.path.join(SCRIPTS, "p0_fix6b_stage2.py"),
             os.path.join(SCRIPTS, "test_p0_fix6b_stage2.py"),
             os.path.join(RUN, "kernel_stage2"),
             os.path.join(RUN, "out", "recheck_stage2.json"),
             os.path.join(RUN, "out", "recheck_stage2.md"),
             os.path.join(RUN, "out", "stage2_manifest.json"),
             os.path.join(RUN, "out", "manifest_stage2.json"),
             os.path.join(PROJECT, "runs", "reports", "p0-fix6b.md")]
    paths = [p for p in paths if os.path.exists(p)]
    paths += args.extra or []
    return token_scan(paths, os.path.join(RUN, "token_scan_stage2.json"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage")
    sub.add_parser("dry-run")
    p = sub.add_parser("finalize")
    p.add_argument("--pulled", default=None)
    p = sub.add_parser("token-scan")
    p.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    if args.cmd == "stage":
        return cmd_stage(args)
    if args.cmd == "dry-run":
        return cmd_dry_run(args)
    if args.cmd == "finalize":
        return cmd_finalize(args)
    if args.cmd == "token-scan":
        return cmd_token_scan(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
