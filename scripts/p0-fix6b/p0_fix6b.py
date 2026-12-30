"""p0-fix6b Mac-side driver: build the VM kernel and dataset stage, dry-run,
finalize (independent comparison of VM recheck numbers against fix5a/fix5c).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen;
DEVIATIONS rows 7-8).  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.

No labels, metadata or features are read or written here.  Inputs read on the
Mac: fix1 config JSONs (thresholds only), fix1/fix5a label-free score files
(hashed and copied to a private Kaggle dataset stage), fix5a_results.json,
fix5c subgroups.json.  Outputs: kernel/ + stage/ + out/ under
runs/paper0/p0-fix6b/.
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
DATASET_ID = "p0author/p0-fix6b-scores"
HEADER = ("POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
          "results seen; DEVIATIONS rows 7-8)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TOL = 1e-6
SALTS = ["p0-split-%02d" % i for i in range(1, 11)]
BACKBONES = ["dinov2ref", "clip", "convnext"]
POOLINGS = ["max", "mean"]
FIX1_DIRS = {"dinov2ref": "fix1-t3", "clip": "fix1-t4", "convnext": "fix1-t5"}
METADATA_SHA = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
METADATA_BYTES = 316209
FIX5A_RESULTS_SHA = "8f47dd7d1044a56f792cb2ad3518c6208f36d3521a44a61370f5c2e803cf5e04"
FIX5C_SUBGROUPS_SHA = "4050a2a56bf7c7e0eddde91929b7c3a0c559336ba58aa0f695489f23d7cbd185"
OP_NAMES = [
    "mean_threshold_A", "mean_threshold_A_restricted",
    "arm_A_sensitivity_at_A_threshold", "arm_A_specificity_at_A_threshold",
    "arm_A_restricted_sensitivity_at_A_threshold",
    "arm_A_restricted_specificity_at_A_threshold",
    "retained_negatives_specificity_at_A_threshold",
    "arm_A_restricted_sensitivity_at_own_threshold",
    "arm_A_restricted_specificity_at_own_threshold",
]
ESTIMANDS = [
    "auroc_A_full", "auroc_A_restricted", "delta_select_A",
    "auroc_C_biopsied", "auroc_C_all", "auroc_C_all_on_biopsied_patients",
    "delta_select_C", "delta_select_C_all_restricted",
    "paired_diff_A_minus_C",
]
FITZ_CATS = ["I", "II", "III", "IV", "V", "VI", "inconsistent", "missing"]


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
    run_dir = RUN
    score_pins = {}
    staged_sources = {}
    # ---- fix1 score files (source for A, A_restricted) ----
    for bb in BACKBONES:
        d = FIX1_DIRS[bb]
        for pool in POOLINGS:
            for salt in SALTS:
                src = os.path.join(PROJECT, "runs", "paper0", d, "scores",
                                   "%s__%s__%s.csv.gz" % (bb, salt, pool))
                name = "%s__%s__%s.bin" % (bb, salt, pool)
                score_pins[name] = sha256_file(src)
                staged_sources[name] = {
                    "src": os.path.relpath(src, PROJECT),
                    "kind": "fix1",
                }
    # ---- fix5a score files (call / cbiop) ----
    f5a_dir = os.path.join(PROJECT, "runs", "paper0", "p0-fix5a", "out",
                           "scores")
    f5a_manifest = load_json(os.path.join(
        PROJECT, "runs", "paper0", "p0-fix5a", "out", "fix5a_manifest.json"))
    f5a_files = f5a_manifest["files"]
    for kind in ("call", "cbiop"):
        for bb in BACKBONES:
            for pool in POOLINGS:
                for salt in SALTS:
                    orig = "%s__%s__%s__%s.csv.gz" % (kind, bb, salt, pool)
                    src = os.path.join(f5a_dir, orig)
                    sha = sha256_file(src)
                    pinned = f5a_files.get("scores/" + orig)
                    if (not isinstance(pinned, dict)
                            or pinned.get("sha256") != sha
                            or pinned.get("bytes") != os.path.getsize(src)):
                        raise SystemExit("fix5a manifest sha mismatch for "
                                         + orig)
                    name = "%s__%s__%s__%s.bin" % (kind, bb, salt, pool)
                    score_pins[name] = sha
                    staged_sources[name] = {
                        "src": os.path.relpath(src, PROJECT),
                        "kind": "fix5a",
                    }
    # ---- thresholds from fix1 configs ----
    thresholds = {}
    thr_config_sha = {}
    for bb in BACKBONES:
        d = FIX1_DIRS[bb]
        for pool in POOLINGS:
            cell = "%s__%s" % (bb, pool)
            thresholds[cell] = {}
            for salt in SALTS:
                cpath = os.path.join(PROJECT, "runs", "paper0", d, "out",
                                     "%s__%s__%s.json" % (bb, salt, pool))
                cfg = load_json(cpath)
                rec = {}
                for arm in ("A", "A_restricted"):
                    tbl = cfg["arms"][arm]["sensitivity_at_spec_0_90"][
                        "threshold_by_fold"]
                    folds = sorted(tbl, key=lambda r: r["fold"])
                    if [int(r["fold"]) for r in folds] != [0, 1, 2, 3, 4]:
                        raise SystemExit("bad fold list " + cpath + " " + arm)
                    rec[arm] = [float(r["threshold"]) for r in folds]
                thresholds[cell][salt] = rec
                thr_config_sha["%s/%s/%s" % (cell, salt, "config")] = \
                    sha256_file(cpath)
    embedded = {
        "header": HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": SLUG,
        "pins": {
            "metadata_sha256": METADATA_SHA,
            "metadata_bytes": METADATA_BYTES,
            "score_files": score_pins,
        },
        "thresholds": thresholds,
        "thresholds_source": (
            "fix1 config JSONs runs/paper0/fix1-{t3,t4,t5}/out/"
            "<backbone>__<salt>__<pooling>.json arms.<A|A_restricted>."
            "sensitivity_at_spec_0_90.threshold_by_fold (read-only; "
            "label-free numeric thresholds)"),
        "constants": {
            "n_boot": 5000,
            "seed": 20261220,
            "salts": SALTS,
            "backbones": BACKBONES,
            "poolings": POOLINGS,
            "region_min_pos": 10,
            "region_min_neg": 10,
            "tolerance": TOL,
        },
    }
    return embedded, staged_sources, thr_config_sha


def cmd_stage(_args):
    embedded, staged_sources, thr_config_sha = build_embedded()
    stage_dir = os.path.join(RUN, "stage")
    os.makedirs(stage_dir, exist_ok=True)
    # copy score files to stage
    n_staged = 0
    for name, info in sorted(staged_sources.items()):
        if info["kind"] != "fix5a":
            continue  # fix1 score files already live in p0-fix1-scores
        src = os.path.join(PROJECT, info["src"])
        dst = os.path.join(stage_dir, name)
        shutil.copyfile(src, dst)
        if sha256_file(dst) != embedded["pins"]["score_files"][name]:
            raise SystemExit("staged copy sha mismatch " + name)
        n_staged += 1
    if n_staged != 120:
        raise SystemExit("expected 120 staged fix5a score files")
    dmeta = {
        "id": DATASET_ID,
        "title": "p0-fix6b-scores",
        "subtitle": "Label-free per-patient OOF scores for Paper 0 recheck",
        "description": (
            "Paper 0 p0-fix6b independent recheck input: label-free "
            "per-patient out-of-fold score files, gzip-compressed CSV with "
            "columns patient_id,arm,partition,pooling,backbone,score (no "
            "labels). 120 files: fix5a Arm C scores (call = C_all, cbiop = "
            "C_biopsied; 3 backbones x 10 p0-splits x 2 poolings). Public "
            "PAD-UFES-20 only (CC BY 4.0). " + HEADER),
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-4.0"}],
        "expectedUpdateFrequency": "not specified",
    }
    write_json(os.path.join(stage_dir, "dataset-metadata.json"), dmeta)
    # kernel
    kdir = os.path.join(RUN, "kernel")
    os.makedirs(kdir, exist_ok=True)
    vm_src = open(os.path.join(SCRIPTS, "vm_recheck.py"),
                  encoding="utf-8").read()
    prefix = ("# generated by scripts/paper0/p0-fix6b/p0_fix6b.py "
              "--stage; do not edit\n"
              "import json as _json\n"
              "EMBEDDED = _json.loads(%r)\n\n"
              % json.dumps(embedded, sort_keys=True))
    main_txt = prefix + vm_src
    with open(os.path.join(kdir, "main.py"), "w", encoding="utf-8") as fh:
        fh.write(main_txt)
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
            DATASET_ID,
        ],
        "kernel_sources": [],
        "competition_sources": [],
        "session_timeout_seconds": 3600,
    }
    write_json(os.path.join(kdir, "kernel-metadata.json"), kmeta)
    manifest = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "kernel_id": KERNEL_ID, "dataset_id": DATASET_ID,
        "n_score_pins": len(embedded["pins"]["score_files"]),
        "n_fix1_score_pins": sum(1 for v in staged_sources.values()
                                 if v["kind"] == "fix1"),
        "n_fix5a_score_pins": sum(1 for v in staged_sources.values()
                                  if v["kind"] == "fix5a"),
        "threshold_config_sha256": thr_config_sha,
        "files": {
            "kernel/main.py": sha256_file(os.path.join(kdir, "main.py")),
            "kernel/kernel-metadata.json": sha256_file(
                os.path.join(kdir, "kernel-metadata.json")),
            "stage/dataset-metadata.json": sha256_file(
                os.path.join(stage_dir, "dataset-metadata.json")),
        },
        "staged_score_files_sha256": {
            k: embedded["pins"]["score_files"][k]
            for k in sorted(embedded["pins"]["score_files"])
        },
        "stage_dir_files_sha256": {
            k: sha256_file(os.path.join(stage_dir, k))
            for k in sorted(os.listdir(stage_dir))
            if k.endswith(".bin")
        },
        "source_files": {
            "fix5a_results.json": FIX5A_RESULTS_SHA,
            "subgroups.json": FIX5C_SUBGROUPS_SHA,
            "metadata_sha256": METADATA_SHA,
        },
    }
    write_json(os.path.join(RUN, "out", "stage_manifest.json"), manifest)
    print(json.dumps({"stage": "ok", "n_pins": len(
        embedded["pins"]["score_files"]),
        "main_sha256": manifest["files"]["kernel/main.py"]}, indent=1))
    return 0


# --------------------------------------------------------------------------
# token scan
# --------------------------------------------------------------------------

TOKEN_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"KGAT_[A-Za-z0-9]{10,}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,}"),
    re.compile(r"sk-[A-Za-z0-9]{10,}"),
    re.compile(r"\b[0-9a-f]{40}\b"),
    re.compile(r"[A-Za-z0-9_\-]{60,}"),
]
HEX40_ALLOW = {
    # public HF revisions / known sha256 prefix-like 40-hex ids
    "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
}
SHA256_ALLOW = re.compile(r"^[0-9a-f]{64}$")


def token_scan(paths, out_path):
    hits = []
    n_files = 0
    for p in paths:
        if os.path.isdir(p):
            for dp, _dn, fns in os.walk(p):
                for fn in fns:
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
        if SHA256_ALLOW.match(tok):
            continue
        for pat in TOKEN_PATTERNS:
            if pat.search(tok):
                if tok in HEX40_ALLOW:
                    continue
                # ignore long numeric / float reprs and json keys
                if re.fullmatch(r"[0-9\.\-eE,+ ]+", tok):
                    continue
                hits.append({"file": os.path.relpath(fp, PROJECT),
                             "shape": pat.pattern, "length": len(tok)})
                break


# --------------------------------------------------------------------------
# dry-run
# --------------------------------------------------------------------------

def cmd_dry_run(_args):
    kdir = os.path.join(RUN, "kernel")
    main_path = os.path.join(kdir, "main.py")
    txt = open(main_path, encoding="utf-8").read()
    compile(txt, main_path, "exec")
    # extract the embedded json
    m = re.search(r"EMBEDDED = _json\.loads\((.*)\)\n", txt)
    if not m:
        raise SystemExit("embedded json not found")
    embedded = json.loads(eval(m.group(1)))  # noqa: S307 (own build output)
    pins = embedded["pins"]
    ns = {"dinov2ref": 0, "clip": 0, "convnext": 0}
    for name in pins["score_files"]:
        bb = name.split("__")[1] if name.startswith(("call__", "cbiop__")) \
            else name.split("__")[0]
        ns[bb] += 1
    stage_dir = os.path.join(RUN, "stage")
    mism = []
    stage_names = [k for k in sorted(os.listdir(stage_dir))
                   if k.endswith(".bin")]
    if len(stage_names) != 120:
        mism.append("stage_file_count_%d" % len(stage_names))
    for name in stage_names:
        p = os.path.join(stage_dir, name)
        if name not in pins["score_files"] or \
                sha256_file(p) != pins["score_files"][name]:
            mism.append(name)
    rec = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "compiles": True,
        "n_score_pins": len(pins["score_files"]),
        "per_backbone_pins": ns,
        "n_threshold_cells": len(embedded["thresholds"]),
        "thresholds_shape_ok": all(
            len(embedded["thresholds"][c]) == 10 and all(
                len(embedded["thresholds"][c][s][a]) == 5
                for s in SALTS for a in ("A", "A_restricted"))
            for c in embedded["thresholds"]),
        "metadata_sha256": pins["metadata_sha256"],
        "stage_files_match": len(mism) == 0,
        "n_staged_fix5a_files": 120,
        "stage_mismatches": mism,
        "dataset_sources": load_json(
            os.path.join(kdir, "kernel-metadata.json"))["dataset_sources"],
        "ok": (len(pins["score_files"]) == 180 and not mism and
               len(embedded["thresholds"]) == 6),
    }
    write_json(os.path.join(RUN, "build_record.json"), rec)
    rc = token_scan([main_path, os.path.join(kdir, "kernel-metadata.json"),
                     os.path.join(RUN, "stage"),
                     os.path.join(SCRIPTS, "vm_recheck.py"),
                     os.path.join(SCRIPTS, "p0_fix6b.py")],
                    os.path.join(RUN, "token_scan_prepush.json"))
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

    def new(self, section, cell, name, yours):
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": None, "yours": yours, "abs_diff": None,
                          "tol": TOL, "status": "NEW"})

    def info(self, section, cell, name, value):
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": None, "yours": value, "abs_diff": None,
                          "tol": None, "status": "INFO"})

    def eq_set(self, section, cell, name, theirs, yours):
        ok = sorted(theirs) == sorted(yours)
        self.rows.append({"section": section, "cell": cell, "name": name,
                          "theirs": sorted(theirs), "yours": sorted(yours),
                          "abs_diff": None, "tol": None,
                          "status": "PASS" if ok else "FAIL"})


def build_items(vm, fix5a, subgroups, fix1_mech):
    it = Items()
    # ---------------- 4.1 estimands ----------------
    for bb in BACKBONES:
        for pool in POOLINGS:
            cell = "%s__%s" % (bb, pool)
            te = fix5a["item1_c_on_all"][cell]["estimands"]
            me = vm["item41"]["cells"][cell]["estimands"]
            for name in ESTIMANDS:
                t = te[name]
                m = me[name]
                base = "%s" % name
                it.num("4.1", cell, base + ".point", t["point"], m["point"])
                it.num("4.1", cell, base + ".ci_lo", t["ci"][0], m["ci"][0])
                it.num("4.1", cell, base + ".ci_hi", t["ci"][1], m["ci"][1])
                it.integer("4.1", cell, base + ".n_used", t["n_used"],
                           m["n_used"])
                it.integer("4.1", cell, base + ".n_dropped", t["n_dropped"],
                           m["n_dropped"])
                for s in SALTS:
                    it.num("4.1", cell, base + ".pp." + s,
                           t["per_partition_point"][s],
                           m["per_partition_point"][s])
            # like-for-like paired (missing CI in theirs)
            tl = (te["delta_select_A"]["point"]
                  - te["delta_select_C_all_restricted"]["point"])
            ml = me["paired_diff_A_minus_C_like_for_like"]
            it.num("4.1", cell,
                   "paired_diff_A_minus_C_like_for_like.point", tl,
                   ml["point"])
            it.new("4.1", cell,
                   "paired_diff_A_minus_C_like_for_like.ci_lo", ml["ci"][0])
            it.new("4.1", cell,
                   "paired_diff_A_minus_C_like_for_like.ci_hi", ml["ci"][1])
            it.info("4.1", cell,
                    "paired_diff_A_minus_C_like_for_like.n_used", ml["n_used"])
            it.info("4.1", cell,
                    "paired_diff_A_minus_C_like_for_like.n_dropped",
                    ml["n_dropped"])
            # shares
            t_share_lfl = (te["delta_select_C_all_restricted"]["point"]
                           / te["delta_select_A"]["point"])
            m_share_lfl = (me["delta_select_C_all_restricted"]["point"]
                           / me["delta_select_A"]["point"])
            it.num("4.1", cell, "share_like_for_like_over_A", t_share_lfl,
                   m_share_lfl)
            t_share_task = (te["delta_select_C"]["point"]
                            / te["delta_select_A"]["point"])
            m_share_task = (me["delta_select_C"]["point"]
                            / me["delta_select_A"]["point"])
            it.num("4.1", cell, "share_task_defined_over_A", t_share_task,
                   m_share_task)
            for nm in ("delta_select_C", "delta_select_C_all_restricted"):
                tcnt = sum(1 for s in SALTS
                           if te[nm]["per_partition_point"][s] > 0)
                mcnt = sum(1 for s in SALTS
                           if me[nm]["per_partition_point"][s] > 0)
                it.integer("4.1", cell, nm + ".partitions_positive", tcnt,
                           mcnt)
            # mechanism split (C from fix5a JSON, A from fix1 configs)
            tm = fix5a["item1_c_on_all"][cell]["mechanism"]
            mm = vm["item41"]["cells"][cell]["mechanism"]
            for k in ("auc_pos_vs_removed_neg", "auc_pos_vs_retained_neg"):
                it.num("4.1-mech", cell, "C_" + k + ".point",
                       tm[k]["point"], mm[k]["point"])
                for s in SALTS:
                    it.num("4.1-mech", cell, "C_" + k + ".pp." + s,
                           tm[k]["per_partition"][s],
                           mm[k]["per_partition"][s])
            for k in ("auc_A_pos_vs_removed_neg", "auc_A_pos_vs_retained_neg"):
                src = "auc_pos_vs_removed_neg" if "removed" in k \
                    else "auc_pos_vs_retained_neg"
                tv = fix1_mech[cell][src]
                it.num("4.1-mech", cell, "A_" + src + ".point",
                       sum(tv) / len(tv), mm[k]["point"])
                for s in SALTS:
                    it.num("4.1-mech", cell, "A_" + src + ".pp." + s,
                           tv[SALTS.index(s)], mm[k]["per_partition"][s])
            # by negative diagnosis (supplementary)
            tdx = tm.get("by_negative_diagnosis", {})
            mdx = mm.get("by_negative_diagnosis", {})
            it.eq_set("4.1-mech-dx", cell, "diagnoses", list(tdx),
                      list(mdx))
            for dx in sorted(tdx):
                for k, mk in (("auc_pos_vs_removed", "auc_pos_vs_removed"),
                              ("auc_pos_vs_retained", "auc_pos_vs_retained"),
                              ("mean_score_removed", "mean_score_removed"),
                              ("mean_score_retained", "mean_score_retained")):
                    mine = mdx[dx][mk]
                    if isinstance(mine, dict):
                        mine = mine["mean_over_partitions"]
                    it.num("4.1-mech-dx", cell, "%s.%s" % (dx, k),
                           tdx[dx][k], mine)
                it.integer("4.1-mech-dx", cell, dx + ".n_removed",
                           tdx[dx]["n_removed"], mdx[dx]["n_removed"])
                it.integer("4.1-mech-dx", cell, dx + ".n_retained",
                           tdx[dx]["n_retained"], mdx[dx]["n_retained"])
    # ---------------- 4.3 fixed threshold ----------------
    for bb in BACKBONES:
        for pool in POOLINGS:
            cell = "%s__%s" % (bb, pool)
            t3 = fix5a["item3_fixed_threshold_operating"][cell]
            m3 = vm["item43"]["cells"][cell]
            for name in OP_NAMES:
                it.num("4.3", cell, name + ".mean",
                       t3["mean_over_partitions"][name],
                       m3["mean_over_partitions"][name])
                for s in SALTS:
                    it.num("4.3", cell, name + ".pp." + s,
                           t3["per_partition"][name][s],
                           m3["per_partition"][name][s])
    # ---------------- 4.4 subgroups ----------------
    t44 = subgroups["tables"]
    m44 = vm["item44"]
    for arm in ("A", "A_restricted"):
        tcells = t44["region_auroc"][arm]["cells"]
        mcells = m44["region"][arm]["cells"]
        it.eq_set("4.4", "region_" + arm, "cell_set", list(tcells),
                  list(mcells))
        for cat in sorted(set(tcells) & set(mcells)):
            for bb in BACKBONES:
                t = tcells[cat]["by_backbone"][bb]
                m = mcells[cat][bb]
                elig = (m["n_pos"] >= 10 and m["n_neg"] >= 10)
                sec = "4.4" if elig else "4.4-supplementary"
                base = "%s.%s" % (cat, bb)
                it.num(sec, "region_" + arm, base + ".auroc", t["auroc"],
                       m["auroc"])
                it.num(sec, "region_" + arm, base + ".ci_lo", t["ci"][0],
                       m["ci"][0])
                it.num(sec, "region_" + arm, base + ".ci_hi", t["ci"][1],
                       m["ci"][1])
                it.integer(sec, "region_" + arm, base + ".n_used",
                           t["n_used"], m["n_used"])
                it.integer(sec, "region_" + arm, base + ".n_dropped",
                           t["n_dropped"], m["n_dropped"])
                for s in SALTS:
                    tv = t["per_partition"][s]
                    mv = m["per_partition"][s]
                    if tv is None or mv is None:
                        it.num(sec, "region_" + arm,
                               base + ".pp." + s, tv, mv)
                    else:
                        it.num(sec, "region_" + arm,
                               base + ".pp." + s, tv, mv)
    # fitzpatrick
    tfitz = t44["fitzpatrick_auroc_biopsied_cohort"]["arms"][
        "A_restricted"]["cells"]
    mfitz = m44["fitzpatrick_biopsied"]
    it.eq_set("4.4", "fitzpatrick_biopsied", "cell_set", list(tfitz),
              [c for c in FITZ_CATS if c in mfitz])
    for cat in FITZ_CATS:
        mcat = mfitz[cat]
        elig = (mcat[BACKBONES[0]]["n_pos"] >= 10
                and mcat[BACKBONES[0]]["n_neg"] >= 10)
        for bb in BACKBONES:
            t = tfitz[cat]["by_backbone"][bb]
            mm = mcat[bb]
            sec = "4.4" if elig else "4.4-supplementary"
            base = "%s.%s" % (cat, bb)
            it.num(sec, "fitzpatrick_biopsied", base + ".auroc",
                   t["auroc"], mm["auroc"])
            if t["ci"] is None or mm["ci"] is None:
                it.num(sec, "fitzpatrick_biopsied", base + ".ci_lo",
                       None if t["ci"] is None else t["ci"][0],
                       None if mm["ci"] is None else mm["ci"][0])
                it.num(sec, "fitzpatrick_biopsied", base + ".ci_hi",
                       None if t["ci"] is None else t["ci"][1],
                       None if mm["ci"] is None else mm["ci"][1])
            else:
                it.num(sec, "fitzpatrick_biopsied", base + ".ci_lo",
                       t["ci"][0], mm["ci"][0])
                it.num(sec, "fitzpatrick_biopsied", base + ".ci_hi",
                       t["ci"][1], mm["ci"][1])
            it.integer(sec, "fitzpatrick_biopsied", base + ".n_used",
                       t["n_used"], mm["n_used"])
            it.integer(sec, "fitzpatrick_biopsied", base + ".n_dropped",
                       t["n_dropped"], mm["n_dropped"])
            for s in SALTS:
                it.num(sec, "fitzpatrick_biopsied", base + ".pp." + s,
                       t["per_partition"][s], mm["per_partition"][s])
    # ---------------- 4.5 ----------------
    it.info("4.5", "dup_T8_T10", "recheckable", False)
    it.info("4.5", "dup_T8_T10", "reason", vm["item45"]["reason"])
    return it.rows


def summarize(rows):
    out = {"PASS": 0, "FAIL": 0, "NEW": 0, "INFO": 0}
    max_diff = 0.0
    for r in rows:
        out[r["status"]] = out.get(r["status"], 0) + 1
        if r["status"] == "PASS" and isinstance(r["abs_diff"], (int, float)):
            max_diff = max(max_diff, float(r["abs_diff"]))
    out["max_abs_diff_pass"] = max_diff
    out["n_items_required"] = sum(
        1 for r in rows if r["section"] in
        ("4.1", "4.1-mech", "4.3", "4.4") and r["status"] != "INFO")
    out["n_fail_required"] = sum(
        1 for r in rows if r["section"] in
        ("4.1", "4.1-mech", "4.3", "4.4") and r["status"] == "FAIL")
    return out


def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    return json.dumps(v)


def render_md(comparison):
    rows = comparison["items"]
    summ = comparison["summary"]
    L = []
    L.append("# p0-fix6b STAGE 1 recheck: independent recompute of fix5a/fix5c "
             "numbers from raw per-patient scores")
    L.append("")
    L.append("**" + HEADER + "**")
    L.append("**Tier X: " + BANNER + "**")
    L.append("**Stamp: " + STAMP + "**")
    L.append("")
    L.append("Task: `runs/tasks/p0-fix6b.md` STAGE 1 only (fix6a stage 2 "
             "pending). Independent implementation "
             "(`scripts/paper0/p0-fix6b/vm_recheck.py`); no code imported or "
             "copied from the analysis scripts. Tolerance "
             "`|theirs - yours| <= 1e-6`; integer counts exact; CIs "
             "recomputed with the protocol bootstrap (seed 20261220, 5,000 "
             "draws, shared patient resample, 95% percentile linear).")
    L.append("")
    fails = [r for r in rows if r["status"] == "FAIL"]
    L.append("## FAIL items first (%d)" % len(fails))
    L.append("")
    if not fails:
        L.append("None. All compared items PASS (new items marked NEW in the "
                 "sections below).")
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
    for k in ("PASS", "FAIL", "NEW", "INFO"):
        L.append("| %s | %d |" % (k, summ.get(k, 0)))
    L.append("")
    L.append("Required sections 4.1, 4.1-mech, 4.3, 4.4: %d items, %d FAIL. "
             "Max |diff| among PASS numeric items: %r." % (
                 summ["n_items_required"], summ["n_fail_required"],
                 summ["max_abs_diff_pass"]))
    L.append("")
    L.append("All values are means over `p0-split-01..10` unless the item "
             "name ends in `.pp.<salt>` (per-partition) or is a threshold "
             "(4.3). Source pins (sha256): `runs/paper0/p0-fix5a/out/"
             "fix5a_results.json` `" + FIX5A_RESULTS_SHA + "`, "
             "`runs/paper0/p0-fix5c/out/subgroups.json` `"
             + FIX5C_SUBGROUPS_SHA + "`, fix1 configs and score files as in "
             "`runs/paper0/p0-fix6b/out/manifest.json`.")
    L.append("")
    for sec, title in [
            ("4.1", "Section 4.1: Arm A/C estimands, paired differences, shares"),
            ("4.1-mech", "Section 4.1: mechanism split (positives vs removed "
                         "/ retained negatives)"),
            ("4.1-mech-dx", "Section 4.1: C mechanism by negative diagnosis "
                            "(supplementary)"),
            ("4.3", "Section 4.3: fixed-threshold operating points"),
            ("4.4", "Section 4.4: region and Fitzpatrick AUROCs (cells with "
                    ">=10 positive and >=10 negative patients)"),
            ("4.4-supplementary", "Section 4.4 supplementary: cells below "
                                  "10/10 (not published per DEVIATIONS row "
                                  "10; checked here for completeness)"),
            ("4.5", "Section 4.5: duplicate rerun T=8 / T=10")]:
        L.append("## " + title)
        L.append("")
        secrows = [r for r in rows if r["section"] == sec]
        if not secrows:
            L.append("(none)")
            L.append("")
            continue
        cells = []
        for r in secrows:
            if r["cell"] not in cells:
                cells.append(r["cell"])
        for cell in cells:
            cr = [r for r in secrows if r["cell"] == cell]
            main = [r for r in cr if ".pp." not in r["name"]]
            pp = [r for r in cr if ".pp." in r["name"]]
            if sec == "4.5":
                for r in cr:
                    L.append("- `%s`: yours=%s (theirs: n/a)" % (
                        r["name"], _fmt(r["yours"])))
                L.append("")
                continue
            L.append("### " + cell)
            L.append("")
            L.append("| item | theirs | yours | abs diff | status |")
            L.append("|---|---:|---:|---:|---|")
            for r in main:
                L.append("| %s | %s | %s | %s | %s |" % (
                    r["name"], _fmt(r["theirs"]), _fmt(r["yours"]),
                    _fmt(r["abs_diff"]) if r["abs_diff"] is None
                    or isinstance(r["abs_diff"], (int, float))
                    else json.dumps(r["abs_diff"]), r["status"]))
            if pp:
                nums = [r for r in pp if isinstance(r["abs_diff"],
                                                    (int, float))]
                statuses = sorted(set(r["status"] for r in pp))
                mx = max((r["abs_diff"] for r in nums), default=None)
                L.append("")
                L.append("Per-partition items (%d): max |diff| = %s, "
                         "statuses = %s." % (len(pp), _fmt(mx),
                                             ",".join(statuses)))
            L.append("")
    return "\n".join(L) + "\n"


def cmd_finalize(args):
    pulled = args.pulled or os.path.join(RUN, "pulled")
    vm_path = None
    for dp, _dn, fns in os.walk(pulled):
        for fn in fns:
            if fn == "vm_result.json":
                vm_path = os.path.join(dp, fn)
    if vm_path is None:
        raise SystemExit("vm_result.json not found under " + pulled)
    vm = load_json(vm_path)
    if vm.get("status") != "OK":
        raise SystemExit("VM result status not OK: %s" % vm.get("status"))
    fix5a_path = os.path.join(PROJECT, "runs", "paper0", "p0-fix5a", "out",
                              "fix5a_results.json")
    sub_path = os.path.join(PROJECT, "runs", "paper0", "p0-fix5c", "out",
                            "subgroups.json")
    if sha256_file(fix5a_path) != FIX5A_RESULTS_SHA:
        raise SystemExit("fix5a_results.json sha mismatch")
    if sha256_file(sub_path) != FIX5C_SUBGROUPS_SHA:
        raise SystemExit("subgroups.json sha mismatch")
    fix5a = load_json(fix5a_path)
    subgroups = load_json(sub_path)
    stage_manifest = load_json(os.path.join(RUN, "out",
                                            "stage_manifest.json"))
    # verify VM inputs against stage manifest
    vm_pins = vm["inputs"]["score_files_sha256"]
    if vm_pins != stage_manifest["staged_score_files_sha256"]:
        raise SystemExit("VM score pins differ from stage manifest")
    if vm["inputs"]["metadata_sha256"] != METADATA_SHA:
        raise SystemExit("VM metadata sha mismatch")
    # fix1 mechanism values (theirs for the A mechanism rows)
    fix1_mech = {}
    for bb in BACKBONES:
        d = FIX1_DIRS[bb]
        for pool in POOLINGS:
            cell = "%s__%s" % (bb, pool)
            vals = {"auc_pos_vs_removed_neg": [],
                    "auc_pos_vs_retained_neg": []}
            for s in SALTS:
                cfg = load_json(os.path.join(
                    PROJECT, "runs", "paper0", d, "out",
                    "%s__%s__%s.json" % (bb, s, pool)))
                m = cfg["mechanism"]
                vals["auc_pos_vs_removed_neg"].append(
                    m["auc_pos_vs_removed_neg"])
                vals["auc_pos_vs_retained_neg"].append(
                    m["auc_pos_vs_retained_neg"])
            fix1_mech[cell] = vals
    rows = build_items(vm, fix5a, subgroups, fix1_mech)
    # order: FAIL first, then the rest (keep section order otherwise)
    fails = [r for r in rows if r["status"] == "FAIL"]
    others = [r for r in rows if r["status"] != "FAIL"]
    rows = fails + others
    summary = summarize(rows)
    comparison = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": SLUG, "stage": 1,
        "tolerance": TOL,
        "sources": {
            "vm_result.json": sha256_file(vm_path),
            "fix5a_results.json": FIX5A_RESULTS_SHA,
            "subgroups.json": FIX5C_SUBGROUPS_SHA,
            "not_rechecked": "p0-fix6a (stage 2 pending)",
        },
        "summary": summary,
        "items": rows,
    }
    out_dir = os.path.join(RUN, "out")
    write_json(os.path.join(out_dir, "recheck.json"), comparison)
    md = render_md(comparison)
    with open(os.path.join(out_dir, "recheck.md"), "w",
              encoding="utf-8") as fh:
        fh.write(md)
    manifest = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": SLUG,
        "files": {
            "out/recheck.json": sha256_file(
                os.path.join(out_dir, "recheck.json")),
            "out/recheck.md": sha256_file(
                os.path.join(out_dir, "recheck.md")),
            "kernel/main.py": stage_manifest["files"]["kernel/main.py"],
            "kernel/kernel-metadata.json": stage_manifest["files"][
                "kernel/kernel-metadata.json"],
        },
        "vm_result_sha256": sha256_file(vm_path),
        "stage_manifest_sha256": sha256_file(os.path.join(
            RUN, "out", "stage_manifest.json")),
        "source_files": {
            "fix5a_results.json": FIX5A_RESULTS_SHA,
            "subgroups.json": FIX5C_SUBGROUPS_SHA,
            "metadata_sha256": METADATA_SHA,
        },
        "summary": summary,
    }
    write_json(os.path.join(out_dir, "manifest.json"), manifest)
    print(json.dumps({"summary": summary}, indent=1))
    return 0


def cmd_token_scan(args):
    paths = [os.path.join(SCRIPTS, "vm_recheck.py"),
             os.path.join(SCRIPTS, "p0_fix6b.py"),
             os.path.join(SCRIPTS, "test_p0_fix6b.py"),
             os.path.join(RUN, "kernel"),
             os.path.join(RUN, "out"),
             os.path.join(PROJECT, "runs", "reports", "p0-fix6b.md")]
    paths = [p for p in paths if os.path.exists(p)]
    paths += args.extra or []
    return token_scan(paths, os.path.join(RUN, "token_scan.json"))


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
