#!/usr/bin/env python3
"""t10_figures.py -- Paper 0 fix1 aggregate tables and figures (Mac, aggregate JSON only).

Protocol banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Reads ONLY verified aggregate JSON results (never per-patient score files,
images, metadata or labels):
  runs/paper0/fix1-t3/out/**  (dinov2ref grid: 22 configs + 2 protocol
                               bootstrap JSONs + manifests)
  runs/paper0/fix1-t4/out/**  (clip grid)
  runs/paper0/fix1-t5/out/**  (convnext grid)
  runs/paper0/fix1-t6/out/**  (dinov2cx11 grid; supplementary, seen-pipeline)
  runs/paper0/fix1-t7/out/**  (duplicate analyses: 36 cells + summary + manifest)
  runs/paper0/fix1-t8/out/**  (negatives description, corrected)

Verification chain: each ticket's finalize_record / finalize file is pinned by
sha256 (refuse on mismatch); every config/bootstrap/cell/result JSON's sha256 is
then checked against the hashes recorded in that anchor and its manifest,
including the pulled copies of the grid configs. Every loaded file's path,
bytes and sha256 are recorded in inputs_manifest.json. Every plotted or tabled
number is read from JSON and carries its source path, sha256 and JSON path.
Missing or unverified input -> fail closed (non-zero exit, no outputs written).

Outputs (under --out-dir):
  figures/fig1_primary_delta_select.{pdf,png}
  figures/fig2_delta_select_backbones_poolings.{pdf,png}
  figures/fig3_duplicate_analyses.{pdf,png}
  figures_manifest.json
  inputs_manifest.json
  tables.json
  tables.md
  NOTES.md

CLI:
  python3 scripts/paper0/rob/t10_figures.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix1-t10 \
      [--pins-json PATH]
  python3 scripts/paper0/rob/t10_figures.py --token-scan \
      [--out-dir runs/paper0/fix1-t10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.compression"] = 0
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-fix1-t10"
PROTOCOL_SHA256 = (
    "8cbe80aed184fbd8f96a51e520796d45076b5bcbf647dad98075d008c9a9f7aa"
)

PROTOCOL_BACKBONES = ("dinov2ref", "clip", "convnext")
SUPPLEMENTARY_BACKBONE = "dinov2cx11"
BACKBONES = PROTOCOL_BACKBONES + (SUPPLEMENTARY_BACKBONE,)
BACKBONE_LABELS = {
    "dinov2ref": "DINOv2-B/14 reference",
    "clip": "CLIP ViT-B/16",
    "convnext": "ConvNeXt-Base",
    "dinov2cx11": "DINOv2-B/14 cx-11",
}
TASK_OF_BACKBONE = {
    "dinov2ref": "fix1-t3",
    "clip": "fix1-t4",
    "convnext": "fix1-t5",
    "dinov2cx11": "fix1-t6",
}
PIN_KEY_OF_BACKBONE = {
    "dinov2ref": "t3_finalize_sha256",
    "clip": "t4_finalize_sha256",
    "convnext": "t5_finalize_sha256",
    "dinov2cx11": "t6_finalize_sha256",
}
POOLINGS = ("max", "mean")
PRESPECIFIED_SALTS = tuple("p0-split-%02d" % i for i in range(1, 11))
SEEN_SALT = "b3-fold"
SALTS = (SEEN_SALT,) + PRESPECIFIED_SALTS
ARMS = ("A", "B", "C", "A_restricted")
DELTA_ESTIMANDS = ("delta_select", "delta_images", "delta_train")
N_CONFIGS_PER_BACKBONE = 22
N_GRID_CONFIGS = len(BACKBONES) * len(SALTS) * len(POOLINGS)

SEEN_LABEL = "SEEN, excluded from primary"
SUPP_LABEL = "supplementary (seen-pipeline)"

DUP_TASK = "fix1-t7"
DUP_ANALYSES = ("group_aware", "duplicate_collapsed")
DUP_BACKBONES = PROTOCOL_BACKBONES
DUP_THRESHOLDS = (6, 8, 10)
N_DUP_CELLS = (len(DUP_ANALYSES) * len(DUP_BACKBONES)
               * len(DUP_THRESHOLDS) * len(POOLINGS))
DUP_SALT = "p0-split-01"
DUP_CI_NOTE = "not defined for single-partition cells"

NEG_TASK = "fix1-t8"
NEG_TABLES = (
    "diagnosis_mix", "age_band", "fitzpatrick", "region",
    "images_per_patient", "image_size_per_patient", "image_size_device",
)
NEG_COHORT_FIELDS = (
    "n_patients", "n_positive_patients", "n_negative_patients", "n_images",
    "n_biopsied_images", "n_biopsied_patients",
    "n_biopsied_positive_patients", "n_biopsied_negative_patients",
    "n_kept_negative_patients", "n_kept_positive_patients",
    "n_removed_negative_patients", "n_non_biopsied_images",
)

DUP_CELL_FIELDS = (
    "n_patients_before", "n_patients_after", "n_patients_dropped",
    "n_images_before", "n_images_after", "n_images_dropped",
    "n_collapse_groups", "n_images_in_collapse_groups",
    "n_patient_label_changes_vs_original_cohort",
)

PINNED_T3_FINALIZE_SHA256 = (
    "e094543543acfb7b783c6ababc344c5c3888b144531aba55a2a055e1722a5691"
)
PINNED_T4_FINALIZE_SHA256 = (
    "0e98a2651e32534ed9842118a8efa220af5c9aa1047c1cee42ab3bf947600337"
)
PINNED_T5_FINALIZE_SHA256 = (
    "6a281c599d676b5f103d33dc3cb6f0332249244cb99ec8b6d6c354d45505615d"
)
PINNED_T6_FINALIZE_SHA256 = (
    "77ca675cbd2232b3e8e47bd138730b66924b62fc1e3ab7a3c4955e24ba2c4732"
)
PINNED_T7_FINALIZE_SHA256 = (
    "c74f1c243fcc0ba6576019faaa97ab7536b140201780da44dc43ac38e5b65243"
)
PINNED_T8_FINALIZE_SHA256 = (
    "3f3e964b8c927cdfd5c99b53a7407d1381ea15763cc08259dceaed0ae0b8964a"
)

PIN_KEYS = (
    "t3_finalize_sha256", "t4_finalize_sha256", "t5_finalize_sha256",
    "t6_finalize_sha256", "t7_finalize_sha256", "t8_finalize_sha256",
)

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "unit_ids", "unit_hash", "case_id", "image_id", "image_ids", "image_key",
    "img_key", "img_id", "img_ids", "lesion_id", "slide_id", "instance_id",
    "score_rows", "scores_rows", "row_scores", "oof_rows", "patient_clusters",
    "per_patient_scores", "patient_scores", "patient_labels",
}

FIGURE_STEMS = {
    "fig1": "fig1_primary_delta_select",
    "fig2": "fig2_delta_select_backbones_poolings",
    "fig3": "fig3_duplicate_analyses",
}


class FigureError(RuntimeError):
    """Fail-closed error."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def display_path(path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (ValueError, OSError):
        return str(p)


def _require(cond, msg):
    if not cond:
        raise FigureError(msg)


def dig(obj, dotted: str):
    """Read a dotted JSON path; fail closed on missing key or wrong type."""
    if dotted == "":
        return obj
    cur = obj
    for key in dotted.split("."):
        if isinstance(cur, dict):
            if key not in cur:
                raise FigureError("missing JSON path: %s" % dotted)
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                idx = int(key)
            except ValueError:
                raise FigureError("bad list index in path: %s" % dotted)
            if idx < 0 or idx >= len(cur):
                raise FigureError("list index out of range: %s" % dotted)
            cur = cur[idx]
        else:
            raise FigureError("path descends into scalar: %s" % dotted)
    return cur


def _require_number(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    _require(np.isfinite(float(value)), "%s is not finite" % what)
    return float(value)


def _require_int(value, what):
    v = _require_number(value, what)
    _require(float(v).is_integer(), "%s is not an integer" % what)
    return int(v)


def _require_ci(value, what):
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             "%s is not a 2-element CI" % what)
    lo = _require_number(value[0], what + "[0]")
    hi = _require_number(value[1], what + "[1]")
    _require(lo <= hi, "%s has lo > hi" % what)
    return [lo, hi]


def assert_aggregate_only(obj, path="root", max_list=100):
    problems = []

    def walk(node, where, depth):
        if depth > 16:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (str(k), where))
                walk(v, where + "." + str(k), depth + 1)
        elif isinstance(node, (list, tuple)):
            if len(node) > int(max_list):
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:int(max_list)]):
                walk(v, "%s[%d]" % (where, i), depth + 1)

    walk(obj, path, 0)
    return problems


def _check_aggregate(obj, label, max_list=100):
    probs = assert_aggregate_only(obj, max_list=max_list)
    _require(not probs, "%s is not aggregate-only: %s" % (label, probs[:3]))


def _read_json(path, label):
    p = Path(path)
    _require(p.is_file(), "missing input %s (%s)" % (label, display_path(p)))
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FigureError("unparseable input %s: %s" % (label, exc))
    _require(isinstance(obj, dict), "input %s is not a JSON object" % label)
    _check_aggregate(obj, label)
    return obj


def _banner_ok(obj, task):
    _require(obj.get("banner") in (BANNER, PROTOCOL_BANNER),
             "%s banner mismatch" % task)


def _expected_dup_ids():
    ids = []
    for analysis in DUP_ANALYSES:
        for bb in DUP_BACKBONES:
            for thr in DUP_THRESHOLDS:
                for pooling in POOLINGS:
                    ids.append("%s__%s__t%d__%s" % (analysis, bb, thr, pooling))
    return tuple(ids)


DUP_CELL_IDS = _expected_dup_ids()


def load_verified_inputs(inputs_root, pins):
    """Load and verify all aggregate JSON inputs; fail closed on any gap."""
    root = Path(inputs_root)
    input_records = []

    def add_record(path, sha, role, verified_against, extra=None):
        entry = {
            "path": display_path(path),
            "bytes": int(Path(path).stat().st_size),
            "sha256": sha,
            "role": role,
            "verified_against": verified_against,
            "verified": True,
        }
        if extra:
            entry.update(extra)
        input_records.append(entry)

    data = {"grid": {}, "bootstrap": {}, "dup": {}, "dup_summary": None,
            "neg": None, "anchors": {}}

    # ------------------------------------------------------------------ #
    # Grid tickets fix1-t3/4/5/6 (4 backbones x 22 configs + 2 bootstraps)
    # ------------------------------------------------------------------ #
    for bb in BACKBONES:
        task = TASK_OF_BACKBONE[bb]
        task_full = "p0-" + task
        task_dir = root / task
        fr_path = task_dir / "out" / "finalize_record.json"
        fr = _read_json(fr_path, "%s finalize_record" % task)
        _require(fr.get("task") == task_full,
                 "%s finalize_record task mismatch" % task)
        _banner_ok(fr, "%s finalize_record" % task)
        _require(fr.get("stamp") == STAMP,
                 "%s finalize_record stamp mismatch" % task)
        _require(fr.get("aggregate_only_ok") is True,
                 "%s finalize aggregate_only_ok not true" % task)
        _require(fr.get("allowlist_ok") is True,
                 "%s finalize allowlist_ok not true" % task)
        fr_sha = sha256_file(fr_path)
        pin_key = PIN_KEY_OF_BACKBONE[bb]
        _require(fr_sha == pins[pin_key],
                 "%s finalize anchor sha256 mismatch: %s != pinned %s"
                 % (task, fr_sha, pins[pin_key]))
        add_record(fr_path, fr_sha, "grid_finalize_anchor",
                   "pinned sha256 (ticket)", {"task": task})
        data["anchors"][task] = {"path": display_path(fr_path),
                                 "sha256": fr_sha}
        _require(int(fr.get("n_configs_finalized", -1))
                 == N_CONFIGS_PER_BACKBONE,
                 "%s finalize n_configs_finalized mismatch" % task)
        _require(int(fr.get("n_protocol_bootstrap_files", -1)) == len(POOLINGS),
                 "%s finalize n_protocol_bootstrap_files mismatch" % task)

        # out manifest + pulled manifest
        man_path = task_dir / "out" / "manifest.json"
        man = _read_json(man_path, "%s manifest" % task)
        man_sha = sha256_file(man_path)
        _require(man_sha == fr.get("final_manifest_sha256"),
                 "%s out manifest sha256 != finalize_record "
                 "final_manifest_sha256" % task)
        _banner_ok(man, "%s manifest" % task)
        _require(man.get("stamp") == STAMP,
                 "%s manifest stamp mismatch" % task)
        _require(man.get("task") == task_full,
                 "%s manifest task mismatch" % task)
        _require(man.get("backbone") == bb,
                 "%s manifest backbone mismatch" % task)
        _require(man.get("all_complete") is True,
                 "%s manifest all_complete not true" % task)
        add_record(man_path, man_sha, "grid_manifest",
                   "finalize_record.final_manifest_sha256", {"task": task})
        pman_path = task_dir / "pulled" / "out" / "manifest.json"
        _require(pman_path.is_file(),
                 "missing pulled manifest %s" % display_path(pman_path))
        pman_sha = sha256_file(pman_path)
        _require(pman_sha == fr.get("pulled_manifest_sha256"),
                 "%s pulled manifest sha256 != finalize_record "
                 "pulled_manifest_sha256" % task)
        add_record(pman_path, pman_sha, "grid_manifest_pulled",
                   "finalize_record.pulled_manifest_sha256", {"task": task})

        # 22 configs
        entries_list = dig(fr, "configs")
        _require(isinstance(entries_list, list)
                 and len(entries_list) == N_CONFIGS_PER_BACKBONE,
                 "%s configs not a list of 22" % task)
        entries = {}
        for ent in entries_list:
            _require(isinstance(ent, dict),
                     "%s config entry not an object" % task)
            cid = ent.get("config_id")
            _require(isinstance(cid, str),
                     "%s config entry missing config_id" % task)
            _require(cid not in entries,
                     "%s duplicate config_id %s" % (task, cid))
            entries[cid] = ent
        expected_ids = set()
        for salt in SALTS:
            for pooling in POOLINGS:
                expected_ids.add("%s__%s__%s" % (bb, salt, pooling))
        _require(set(entries) == expected_ids,
                 "%s config set mismatch (expected %d configs)"
                 % (task, len(expected_ids)))
        data["grid"][bb] = {}
        for salt in SALTS:
            data["grid"][bb][salt] = {}
            for pooling in POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                ent = entries[cid]
                _require(ent.get("status") == "OK",
                         "%s status not OK" % cid)
                out_path = task_dir / "out" / ("%s.json" % cid)
                pulled_path = (task_dir / "pulled" / "out"
                               / ("%s.json" % cid))
                _require(out_path.is_file(),
                         "missing config %s" % display_path(out_path))
                _require(pulled_path.is_file(),
                         "missing pulled config %s" % display_path(pulled_path))
                out_sha = sha256_file(out_path)
                pulled_sha = sha256_file(pulled_path)
                _require(out_sha == ent.get("final_json_sha256"),
                         "%s out sha256 != finalize_record final_json_sha256"
                         % cid)
                _require(pulled_sha == ent.get("source_json_sha256"),
                         "%s pulled sha256 != finalize_record "
                         "source_json_sha256" % cid)
                obj = _read_json(out_path, "config %s" % cid)
                _require(obj.get("config_id") == cid,
                         "config %s config_id field mismatch" % cid)
                _require(obj.get("backbone") == bb,
                         "config %s backbone field mismatch" % cid)
                _require(obj.get("salt") == salt,
                         "config %s salt field mismatch" % cid)
                _require(obj.get("pooling") == pooling,
                         "config %s pooling field mismatch" % cid)
                _require(obj.get("status") == "OK",
                         "config %s status not OK" % cid)
                _banner_ok(obj, "config %s" % cid)
                _require(obj.get("stamp") == STAMP,
                         "config %s stamp mismatch" % cid)
                _require(obj.get("task") == task_full,
                         "config %s task mismatch" % cid)
                add_record(out_path, out_sha, "grid_config_result",
                           "finalize_record.final_json_sha256",
                           {"config_id": cid})
                add_record(pulled_path, pulled_sha,
                           "grid_config_result_pulled",
                           "finalize_record.source_json_sha256",
                           {"config_id": cid})
                data["grid"][bb][salt][pooling] = {
                    "obj": obj,
                    "path": display_path(out_path),
                    "sha256": out_sha,
                    "config_id": cid,
                }

        # 2 protocol bootstrap JSONs
        pbs = fr.get("protocol_bootstrap_files")
        _require(isinstance(pbs, list) and len(pbs) == len(POOLINGS),
                 "%s protocol_bootstrap_files not 2 entries" % task)
        pb_map = {}
        for pb in pbs:
            _require(isinstance(pb, dict),
                     "%s protocol bootstrap entry not an object" % task)
            pb_map[pb.get("pooling")] = pb
        _require(set(pb_map) == set(POOLINGS),
                 "%s protocol bootstrap poolings mismatch" % task)
        for pooling in POOLINGS:
            pb = pb_map[pooling]
            fn = "protocol_bootstrap__%s__%s.json" % (bb, pooling)
            _require(pb.get("file") == fn,
                     "%s protocol bootstrap file name mismatch" % task)
            _require(pb.get("backbone") == bb,
                     "%s protocol bootstrap backbone mismatch" % task)
            _require(int(pb.get("n_draws", -1)) == 5000,
                     "%s protocol bootstrap n_draws mismatch" % task)
            out_p = task_dir / "out" / fn
            pulled_p = task_dir / "pulled" / "out" / fn
            _require(out_p.is_file(),
                     "missing protocol bootstrap %s" % display_path(out_p))
            _require(pulled_p.is_file(),
                     "missing pulled protocol bootstrap %s"
                     % display_path(pulled_p))
            out_sha = sha256_file(out_p)
            pulled_sha = sha256_file(pulled_p)
            _require(out_sha == pb.get("final_sha256"),
                     "%s protocol bootstrap out sha256 mismatch" % fn)
            _require(pulled_sha == pb.get("source_sha256"),
                     "%s protocol bootstrap pulled sha256 mismatch" % fn)
            obj = _read_json(out_p, "protocol bootstrap %s" % fn)
            _require(obj.get("task") == task_full,
                     "%s task mismatch" % fn)
            _banner_ok(obj, fn)
            _require(obj.get("stamp") == STAMP,
                     "%s stamp mismatch" % fn)
            _require(obj.get("backbone") == bb,
                     "%s backbone mismatch" % fn)
            _require(obj.get("pooling") == pooling,
                     "%s pooling mismatch" % fn)
            _require(int(obj.get("seed", -1)) == 20261220,
                     "%s seed mismatch" % fn)
            _require(int(obj.get("n_draws", -1)) == 5000,
                     "%s n_draws mismatch" % fn)
            salts = dig(obj, "partition_salts")
            _require(isinstance(salts, list)
                     and set(salts) == set(PRESPECIFIED_SALTS),
                     "%s partition_salts mismatch" % fn)
            ests = dig(obj, "estimands")
            _require(set(ests) == set(DELTA_ESTIMANDS),
                     "%s estimands keys mismatch" % fn)
            for est in DELTA_ESTIMANDS:
                e = ests[est]
                _require_ci(e.get("ci"), "%s %s ci" % (fn, est))
                n_used = _require_int(e.get("n_used"), "%s %s n_used" % (fn, est))
                n_drop = _require_int(e.get("n_dropped"),
                                      "%s %s n_dropped" % (fn, est))
                _require(n_used + n_drop == int(obj["n_draws"]),
                         "%s %s n_used + n_dropped != n_draws" % (fn, est))
                pp = dig(e, "per_partition_point")
                _require(isinstance(pp, dict)
                         and set(pp) == set(PRESPECIFIED_SALTS),
                         "%s %s per_partition_point keys mismatch"
                         % (fn, est))
                mean_pp = sum(float(pp[s]) for s in PRESPECIFIED_SALTS) / 10.0
                _require(abs(mean_pp - _require_number(e.get("point"),
                                                        "%s %s point" % (fn, est)))
                         <= 1e-9,
                         "%s %s point != mean over 10 pre-specified partitions"
                         % (fn, est))
            add_record(out_p, out_sha, "protocol_bootstrap",
                       "finalize_record.protocol_bootstrap_files.final_sha256",
                       {"task": task, "backbone": bb, "pooling": pooling})
            add_record(pulled_p, pulled_sha,
                       "protocol_bootstrap_pulled",
                       "finalize_record.protocol_bootstrap_files.source_sha256",
                       {"task": task, "backbone": bb, "pooling": pooling})
            data["bootstrap"][(bb, pooling)] = {
                "obj": obj,
                "path": display_path(out_p),
                "sha256": out_sha,
                "config_id": "protocol_bootstrap__%s__%s" % (bb, pooling),
            }

    # ------------------------------------------------------------------ #
    # fix1-t7 duplicate analyses (36 cells + summary + manifest)
    # ------------------------------------------------------------------ #
    td7 = root / DUP_TASK
    out7 = td7 / "out"
    fr7_path = out7 / "finalize_record.json"
    fr7 = _read_json(fr7_path, "fix1-t7 finalize_record")
    _require(fr7.get("task") == "p0-fix1-t7",
             "fix1-t7 finalize_record task mismatch")
    _banner_ok(fr7, "fix1-t7 finalize_record")
    _require(fr7.get("stamp") == STAMP,
             "fix1-t7 finalize_record stamp mismatch")
    _require(fr7.get("protocol_banner") == PROTOCOL_BANNER,
             "fix1-t7 finalize_record protocol_banner mismatch")
    _require(fr7.get("ok") is True and fr7.get("status") == "PASS",
             "fix1-t7 finalize not PASS")
    _require(int(fr7.get("n_cells", -1)) == N_DUP_CELLS,
             "fix1-t7 finalize n_cells mismatch")
    _require(int(fr7.get("n_cells_complete", -1)) == N_DUP_CELLS
             and int(fr7.get("n_cells_expected", -1)) == N_DUP_CELLS,
             "fix1-t7 finalize n_cells complete/expected mismatch")
    verify7 = dig(fr7, "verify")
    _require(verify7.get("ok") is True, "fix1-t7 finalize verify not ok")
    _require(dig(verify7, "checks.cell_shas_match_manifest") is True,
             "fix1-t7 verify cell_shas_match_manifest not true")
    _require(dig(verify7, "checks.cells_aggregate_only") is True,
             "fix1-t7 verify cells_aggregate_only not true")
    fr7_sha = sha256_file(fr7_path)
    _require(fr7_sha == pins["t7_finalize_sha256"],
             "fix1-t7 finalize anchor sha256 mismatch: %s != pinned %s"
             % (fr7_sha, pins["t7_finalize_sha256"]))
    add_record(fr7_path, fr7_sha, "dup_finalize_anchor",
               "pinned sha256 (ticket)", {"task": DUP_TASK})
    data["anchors"][DUP_TASK] = {"path": display_path(fr7_path),
                                 "sha256": fr7_sha}

    man7_path = out7 / "manifest.json"
    man7 = _read_json(man7_path, "fix1-t7 manifest")
    man7_sha = sha256_file(man7_path)
    _require(man7_sha == fr7.get("final_manifest_sha256"),
             "fix1-t7 manifest sha256 != finalize_record final_manifest_sha256")
    _banner_ok(man7, "fix1-t7 manifest")
    _require(man7.get("stamp") == STAMP, "fix1-t7 manifest stamp mismatch")
    _require(man7.get("protocol_banner") == PROTOCOL_BANNER,
             "fix1-t7 manifest protocol_banner mismatch")
    _require(man7.get("status") == "OK", "fix1-t7 manifest status not OK")
    _require(int(man7.get("n_cells_complete", -1)) == N_DUP_CELLS
             and int(man7.get("n_cells_expected", -1)) == N_DUP_CELLS,
             "fix1-t7 manifest n_cells mismatch")
    _require(dig(man7, "summary.sha256") == fr7.get("summary_sha256"),
             "fix1-t7 manifest summary sha != finalize summary_sha256")
    add_record(man7_path, man7_sha, "dup_manifest",
               "finalize_record.final_manifest_sha256", {"task": DUP_TASK})

    sum7_path = out7 / "dup_summary.json"
    sum7 = _read_json(sum7_path, "fix1-t7 dup_summary")
    sum7_sha = sha256_file(sum7_path)
    _require(sum7_sha == fr7.get("summary_sha256"),
             "fix1-t7 dup_summary sha != finalize summary_sha256")
    _require(sum7_sha == dig(man7, "summary.sha256"),
             "fix1-t7 dup_summary sha != manifest summary sha256")
    _banner_ok(sum7, "fix1-t7 dup_summary")
    _require(sum7.get("stamp") == STAMP,
             "fix1-t7 dup_summary stamp mismatch")
    _require(sum7.get("status") == "OK",
             "fix1-t7 dup_summary status not OK")
    _require(int(sum7.get("n_cells_complete", -1)) == N_DUP_CELLS
             and int(sum7.get("n_cells_expected", -1)) == N_DUP_CELLS,
             "fix1-t7 dup_summary n_cells mismatch")
    add_record(sum7_path, sum7_sha, "dup_summary",
               "finalize_record.summary_sha256", {"task": DUP_TASK})
    data["dup_summary"] = {"obj": sum7, "path": display_path(sum7_path),
                           "sha256": sum7_sha}

    cells_manifest = dig(man7, "cells")
    _require(isinstance(cells_manifest, dict),
             "fix1-t7 manifest cells not an object")
    _require(set(cells_manifest) == set(DUP_CELL_IDS),
             "fix1-t7 manifest cell set mismatch (expected %d cells)"
             % len(DUP_CELL_IDS))
    ff7 = dig(man7, "final_files_sha256")
    _require(isinstance(ff7, dict), "fix1-t7 manifest final_files_sha256 not an object")
    for cid in DUP_CELL_IDS:
        ent = cells_manifest[cid]
        _require(ent.get("status") == "OK", "fix1-t7 cell %s not OK" % cid)
        cell_path = out7 / "cells" / ("%s.json" % cid)
        _require(cell_path.is_file(),
                 "missing duplicate cell %s" % display_path(cell_path))
        cell_sha = sha256_file(cell_path)
        _require(cell_sha == ent.get("sha256"),
                 "fix1-t7 cell %s sha256 != manifest cells sha256" % cid)
        _require(cell_sha == ff7.get("out/cells/%s.json" % cid),
                 "fix1-t7 cell %s sha256 != manifest final_files_sha256" % cid)
        _require(int(ent.get("bytes", -1)) == cell_path.stat().st_size,
                 "fix1-t7 cell %s bytes != manifest bytes" % cid)
        obj = _read_json(cell_path, "duplicate cell %s" % cid)
        _require(obj.get("task") == "p0-fix1-t7",
                 "cell %s task mismatch" % cid)
        _require(obj.get("cell_id") == cid,
                 "cell %s cell_id field mismatch" % cid)
        _require(obj.get("status") == "OK", "cell %s status not OK" % cid)
        _banner_ok(obj, "cell %s" % cid)
        _require(obj.get("stamp") == STAMP,
                 "cell %s stamp mismatch" % cid)
        _require(obj.get("protocol_banner") == PROTOCOL_BANNER,
                 "cell %s protocol_banner mismatch" % cid)
        _require(obj.get("analysis") in DUP_ANALYSES,
                 "cell %s analysis mismatch" % cid)
        _require(obj.get("backbone") in DUP_BACKBONES,
                 "cell %s backbone mismatch" % cid)
        _require(obj.get("threshold") in DUP_THRESHOLDS
                 and not isinstance(obj.get("threshold"), bool),
                 "cell %s threshold mismatch" % cid)
        _require(obj.get("pooling") in POOLINGS,
                 "cell %s pooling mismatch" % cid)
        _require(obj.get("salt") == DUP_SALT,
                 "cell %s salt mismatch" % cid)
        _require(obj.get("ci") is None and dig(obj, "primary_delta_select.ci") is None,
                 "cell %s CI should be null for a single-partition cell" % cid)
        _require(obj.get("protocol_ci_computed") is False,
                 "cell %s protocol_ci_computed should be false" % cid)
        add_record(cell_path, cell_sha, "dup_cell_result",
                   "manifest.cells.%s.sha256" % cid, {"cell_id": cid})
        data["dup"][cid] = {"obj": obj, "path": display_path(cell_path),
                            "sha256": cell_sha, "cell_id": cid}

    # ------------------------------------------------------------------ #
    # fix1-t8 negatives description (corrected)
    # ------------------------------------------------------------------ #
    td8 = root / NEG_TASK
    fin8_path = td8 / "finalize.json"
    fin8 = _read_json(fin8_path, "fix1-t8 finalize")
    _require(fin8.get("task") == "p0-fix1-t8",
             "fix1-t8 finalize task mismatch")
    _banner_ok(fin8, "fix1-t8 finalize")
    _require(fin8.get("stamp") == STAMP,
             "fix1-t8 finalize stamp mismatch")
    _require(fin8.get("ok") is True and fin8.get("status") == "PASS",
             "fix1-t8 finalize not PASS")
    checks8 = dig(fin8, "checks")
    for ck, cv in checks8.items():
        if isinstance(cv, bool):
            _require(cv is True, "fix1-t8 finalize check %s not true" % ck)
    res_sha = checks8.get("results_sha256")
    _require(isinstance(res_sha, str) and len(res_sha) == 64,
             "fix1-t8 finalize results_sha256 missing")
    fin8_sha = sha256_file(fin8_path)
    _require(fin8_sha == pins["t8_finalize_sha256"],
             "fix1-t8 finalize anchor sha256 mismatch: %s != pinned %s"
             % (fin8_sha, pins["t8_finalize_sha256"]))
    add_record(fin8_path, fin8_sha, "neg_finalize_anchor",
               "pinned sha256 (ticket)", {"task": NEG_TASK})
    data["anchors"][NEG_TASK] = {"path": display_path(fin8_path),
                                 "sha256": fin8_sha}

    res8_path = td8 / "out" / "p0r8_result.json"
    _require(res8_path.is_file(),
             "missing negatives result %s" % display_path(res8_path))
    res8 = _read_json(res8_path, "fix1-t8 result")
    res8_sha = sha256_file(res8_path)
    _require(res8_sha == res_sha,
             "fix1-t8 result sha256 != finalize checks.results_sha256")
    _require(res8.get("task") == "p0-fix1-t8",
             "fix1-t8 result task mismatch")
    _require(res8.get("status") == "OK",
             "fix1-t8 result status not OK")
    _banner_ok(res8, "fix1-t8 result")
    _require(res8.get("stamp") == STAMP,
             "fix1-t8 result stamp mismatch")
    add_record(res8_path, res8_sha, "neg_result",
               "finalize.checks.results_sha256", {"task": NEG_TASK})

    man8_path = td8 / "out" / "p0r8_manifest.json"
    man8 = _read_json(man8_path, "fix1-t8 manifest")
    man8_sha = sha256_file(man8_path)
    _require(man8.get("task") == "p0-fix1-t8",
             "fix1-t8 manifest task mismatch")
    _banner_ok(man8, "fix1-t8 manifest")
    _require(man8.get("stamp") == STAMP,
             "fix1-t8 manifest stamp mismatch")
    _require(man8.get("status") == "OK",
             "fix1-t8 manifest status not OK")
    files8 = dig(man8, "files")
    for fn, rec in files8.items():
        fp = td8 / "out" / fn
        _require(fp.is_file(),
                 "missing fix1-t8 manifest file %s" % display_path(fp))
        fsha = sha256_file(fp)
        _require(fsha == rec.get("sha256"),
                 "fix1-t8 manifest file %s sha256 mismatch" % fn)
        _require(int(rec.get("bytes", -1)) == fp.stat().st_size,
                 "fix1-t8 manifest file %s bytes mismatch" % fn)
        if fn == "p0r8_result.json":
            _require(fsha == res8_sha,
                     "fix1-t8 manifest result sha != result sha")
            add_record(fp, fsha, "neg_manifest",
                       "manifest.files.p0r8_result.json", {"task": NEG_TASK})
        else:
            add_record(fp, fsha, "neg_events",
                       "manifest.files.%s" % fn, {"task": NEG_TASK})
    add_record(man8_path, man8_sha, "neg_manifest_file",
               "read + file-hash checks", {"task": NEG_TASK})

    cohort8 = dig(res8, "cohort")
    for f in NEG_COHORT_FIELDS:
        _require(f in cohort8, "fix1-t8 cohort missing %s" % f)
    _require(_require_int(cohort8["n_positive_patients"], "n_pos")
             + _require_int(cohort8["n_negative_patients"], "n_neg")
             == _require_int(cohort8["n_patients"], "n_patients"),
             "t8 positive + negative patients != n_patients")
    _require(_require_int(cohort8["n_biopsied_images"], "n_bio")
             + _require_int(cohort8["n_non_biopsied_images"], "n_non_bio")
             == _require_int(cohort8["n_images"], "n_images"),
             "t8 biopsied + non-biopsied images != n_images")
    _require(_require_int(cohort8["n_kept_negative_patients"], "kept")
             + _require_int(cohort8["n_removed_negative_patients"], "removed")
             == _require_int(cohort8["n_negative_patients"], "n_neg"),
             "t8 kept + removed negative patients != n_negative_patients")
    _require(res8.get("kept_plus_removed_equals_n_negative") is True,
             "t8 kept_plus_removed flag not true")
    _require(_require_int(cohort8["n_negative_kept_plus_removed"],
                          "n_negative_kept_plus_removed")
             == _require_int(cohort8["n_negative_patients"], "n_neg"),
             "t8 kept+removed total != n_negative_patients")
    ver8 = dig(res8, "verification")
    _require(ver8.get("counts_match") is True
             and ver8.get("class_counts_match") is True
             and ver8.get("kept_plus_removed_equals_730") is True,
             "t8 verification flags not true")
    _require(ver8.get("counts_mismatches") == []
             and ver8.get("table_problems") == [],
             "t8 verification reported mismatches")
    tp8 = dig(res8, "tables_present")
    _require(isinstance(tp8, list) and set(tp8) == set(NEG_TABLES),
             "t8 tables_present mismatch")
    tabs8 = dig(res8, "tables")
    _require(isinstance(tabs8, dict) and set(tabs8) == set(NEG_TABLES),
             "t8 tables keys mismatch")
    data["neg"] = {"obj": res8, "path": display_path(res8_path),
                   "sha256": res8_sha}

    return data, input_records


# --------------------------------------------------------------------------- #
# Tracing helpers (every number -> source path + sha256 + JSON path)
# --------------------------------------------------------------------------- #
class Tracer:
    """Records every plotted number with its JSON source path and sha256."""

    def __init__(self):
        self.items = []
        self.derived = []

    def raw(self, label, value, source, json_path):
        if isinstance(value, (list, tuple)):
            return [self.raw("%s[%d]" % (label, i), v, source,
                             "%s.%d" % (json_path, i))
                    for i, v in enumerate(value)]
        val = _require_number(value, label)
        self.items.append({
            "label": label,
            "value": float(val),
            "source_path": source["path"],
            "source_sha256": source["sha256"],
            "json_path": json_path,
        })
        return val

    def derived_value(self, label, value, formula, sources):
        self.derived.append({
            "label": label,
            "value": int(value) if isinstance(value, int) else float(value),
            "formula": formula,
            "sources": sources,
        })


def _src(src_entry):
    return {"path": src_entry["path"], "sha256": src_entry["sha256"]}


def _tag(value, source, json_path):
    """Wrap one numeric/bool value with its source file + sha256 + JSON path."""
    if isinstance(value, bool):
        return {"value": bool(value), "source_path": source["path"],
                "source_sha256": source["sha256"], "json_path": json_path}
    if isinstance(value, (int, float)):
        _require(np.isfinite(float(value)), "%s is not finite" % json_path)
        val = int(value) if isinstance(value, int) else float(value)
        return {"value": val, "source_path": source["path"],
                "source_sha256": source["sha256"], "json_path": json_path}
    raise FigureError("tag expected a numeric/bool value at %s" % json_path)


def _tag_int(value, source, json_path):
    v = _require_int(value, json_path)
    return {"value": v, "source_path": source["path"],
            "source_sha256": source["sha256"], "json_path": json_path}


def _derived(value, formula, sources):
    return {"value": int(value) if isinstance(value, int) else float(value),
            "formula": formula, "sources": sources}


def _tag_tree(obj, source, prefix=""):
    """Recursively wrap every numeric/bool leaf with a source tag."""
    if isinstance(obj, dict):
        return {str(k): _tag_tree(v, source,
                                  (prefix + "." + str(k)) if prefix else str(k))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tag_tree(v, source, "%s.%d" % (prefix, i))
                for i, v in enumerate(obj)]
    if isinstance(obj, bool):
        return _tag(obj, source, prefix)
    if isinstance(obj, (int, float)):
        return _tag(obj, source, prefix)
    return obj


def _config_labels(bb, salt):
    labels = []
    if bb == SUPPLEMENTARY_BACKBONE:
        labels.append(SUPP_LABEL)
    if salt == SEEN_SALT:
        labels.append(SEEN_LABEL)
    if not labels:
        labels.append("pre-specified")
    return labels


def _banners():
    return {"protocol_banner": PROTOCOL_BANNER, "banner": BANNER,
            "stamp": STAMP}


def _sign_string(value):
    if value > 0:
        return "+"
    if value < 0:
        return "-"
    return "0"


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def build_primary_table(data):
    b = data["bootstrap"][("dinov2ref", "max")]
    bo = b["obj"]
    bsrc = _src(b)
    n_draws = _require_int(dig(bo, "n_draws"), "n_draws")

    estimands = {}
    sign_sources_by_est = {}
    per_partition = []
    for est in DELTA_ESTIMANDS:
        e = dig(bo, "estimands.%s" % est)
        point = _tag(dig(e, "point"), bsrc, "estimands.%s.point" % est)
        ci = [_tag(dig(e, "ci.0"), bsrc, "estimands.%s.ci.0" % est),
              _tag(dig(e, "ci.1"), bsrc, "estimands.%s.ci.1" % est)]
        _require(ci[0]["value"] <= point["value"] <= ci[1]["value"],
                 "primary %s point outside protocol CI" % est)
        n_used = _tag_int(dig(e, "n_used"), bsrc, "estimands.%s.n_used" % est)
        n_dropped = _tag_int(dig(e, "n_dropped"), bsrc,
                             "estimands.%s.n_dropped" % est)
        pp = dig(e, "per_partition_point")
        sources = []
        for salt in PRESPECIFIED_SALTS:
            sources.append(_tag(pp[salt], bsrc,
                                "estimands.%s.per_partition_point.%s"
                                % (est, salt)))
        pos = sum(1 for salt in PRESPECIFIED_SALTS if float(pp[salt]) > 0)
        neg = sum(1 for salt in PRESPECIFIED_SALTS if float(pp[salt]) < 0)
        zero = len(PRESPECIFIED_SALTS) - pos - neg
        estimands[est] = {
            "point": point,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "n_used": n_used,
            "n_dropped": n_dropped,
            "sign_count_positive": _derived(
                pos, "count(estimands.%s.per_partition_point > 0) over "
                "p0-split-01..10" % est, sources),
            "sign_count_negative": _derived(
                neg, "count(estimands.%s.per_partition_point < 0) over "
                "p0-split-01..10" % est, sources),
            "sign_count_zero": _derived(
                zero, "count(estimands.%s.per_partition_point == 0) over "
                "p0-split-01..10" % est, sources),
        }
        sign_sources_by_est[est] = sources

    for salt in PRESPECIFIED_SALTS:
        row = {"salt": salt, "label": "pre-specified"}
        for est in DELTA_ESTIMANDS:
            e = dig(bo, "estimands.%s" % est)
            row[est] = _tag(dig(e, "per_partition_point.%s" % salt), bsrc,
                            "estimands.%s.per_partition_point.%s" % (est, salt))
        per_partition.append(row)

    seen_cfg = data["grid"]["dinov2ref"][SEEN_SALT]["max"]
    seen_obj = seen_cfg["obj"]
    seen_src = _src(seen_cfg)
    seen_points = {
        "delta_select": _tag(dig(seen_obj, "primary_delta_select.point"),
                             seen_src, "primary_delta_select.point"),
        "delta_images": _tag(dig(seen_obj, "secondary_deltas.delta_images.point"),
                             seen_src, "secondary_deltas.delta_images.point"),
        "delta_train": _tag(dig(seen_obj, "secondary_deltas.delta_train.point"),
                            seen_src, "secondary_deltas.delta_train.point"),
    }

    three = {}
    for pooling in POOLINGS:
        signs = {}
        pos_points = []
        n_pos = 0
        for bb in PROTOCOL_BACKBONES:
            sb = data["bootstrap"][(bb, pooling)]
            src = _src(sb)
            pt = _tag(dig(sb["obj"], "estimands.delta_select.point"), src,
                      "estimands.delta_select.point")
            if pt["value"] > 0:
                n_pos += 1
                pos_points.append(pt)
            signs[bb] = {"point": pt,
                         "sign": _sign_string(pt["value"])}
        three[pooling] = {
            "signs": signs,
            "n_positive": _derived(
                n_pos,
                "count(protocol backbones with mean delta_select point > 0) "
                "out of 3, pooling=%s" % pooling,
                [signs[bb]["point"] for bb in PROTOCOL_BACKBONES]),
            "n_backbones": _derived(
                len(PROTOCOL_BACKBONES),
                "number of protocol backbones (dinov2ref, clip, convnext)",
                [signs[bb]["point"] for bb in PROTOCOL_BACKBONES]),
        }

    meta = {
        "seed": _tag_int(dig(bo, "seed"), bsrc, "seed"),
        "n_draws": _tag_int(n_draws, bsrc, "n_draws"),
        "alpha": _tag(dig(bo, "alpha"), bsrc, "alpha"),
        "n_patients_full": _tag_int(dig(bo, "n_patients_full"), bsrc,
                                    "n_patients_full"),
        "n_patients_restricted": _tag_int(dig(bo, "n_patients_restricted"),
                                          bsrc, "n_patients_restricted"),
    }
    return {
        **_banners(),
        "table_id": "primary",
        "primary_backbone": "dinov2ref",
        "primary_pooling": "max",
        "definition": (
            "Primary = DINOv2-B/14 reference (dinov2ref) x max pooling; "
            "estimate = mean over the 10 pre-specified partitions "
            "p0-split-01..10; protocol 95% CI from "
            "protocol_bootstrap__dinov2ref__max.json (seed 20261220, 5000 "
            "draws); b3-fold is SEEN and excluded from the primary estimate."
        ),
        "bootstrap_meta": meta,
        "estimands": estimands,
        "per_partition": per_partition,
        "b3_fold_seen": {
            "salt": SEEN_SALT,
            "label": SEEN_LABEL,
            "note": "seen partition, excluded from primary; not used in the "
                    "primary estimate",
            "points": seen_points,
        },
        "three_backbone_mean_signs": three,
        "supplementary_note": (
            "dinov2cx11 is supplementary (seen-pipeline) and excluded from "
            "the primary estimate and from the 3-backbone sign summary."
        ),
    }


def build_grid_table(data):
    rows = []
    ref_arm_counts = None
    ref_src = None
    for bb in BACKBONES:
        for salt in SALTS:
            for pooling in POOLINGS:
                cfg = data["grid"][bb][salt][pooling]
                o = cfg["obj"]
                src = _src(cfg)
                cid = cfg["config_id"]
                vals = {}
                for arm in ARMS:
                    vals["auroc_%s" % arm] = _tag(
                        dig(o, "arms.%s.auroc" % arm), src,
                        "arms.%s.auroc" % arm)
                ds = _tag(dig(o, "primary_delta_select.point"), src,
                          "primary_delta_select.point")
                di = _tag(dig(o, "secondary_deltas.delta_images.point"), src,
                          "secondary_deltas.delta_images.point")
                dt = _tag(dig(o, "secondary_deltas.delta_train.point"), src,
                          "secondary_deltas.delta_train.point")
                vals["delta_select"] = ds
                vals["delta_images"] = di
                vals["delta_train"] = dt
                for arm in ARMS:
                    base = "arms.%s.sensitivity_at_spec_0_90" % arm
                    vals["sensitivity_%s" % arm] = _tag(
                        dig(o, base + ".sensitivity"), src,
                        base + ".sensitivity")
                    vals["specificity_%s" % arm] = _tag(
                        dig(o, base + ".achieved_specificity"), src,
                        base + ".achieved_specificity")
                    vals["calibration_slope_%s" % arm] = _tag(
                        dig(o, "arms.%s.calibration.slope" % arm), src,
                        "arms.%s.calibration.slope" % arm)
                    vals["calibration_intercept_%s" % arm] = _tag(
                        dig(o, "arms.%s.calibration.intercept" % arm), src,
                        "arms.%s.calibration.intercept" % arm)
                vals["identity_residual"] = _tag(
                    dig(o, "mechanism.identity_residual"), src,
                    "mechanism.identity_residual")
                vals["identity_tolerance"] = _tag(
                    dig(o, "mechanism.identity_tolerance"), src,
                    "mechanism.identity_tolerance")
                vals["identity_estimate"] = _tag(
                    dig(o, "mechanism.identity_estimate"), src,
                    "mechanism.identity_estimate")
                vals["identity_applicable"] = _tag(
                    dig(o, "mechanism.identity_applicable"), src,
                    "mechanism.identity_applicable")
                # structural identities (fail closed on mismatch)
                auroc = {arm: vals["auroc_%s" % arm]["value"] for arm in ARMS}
                _require(abs(ds["value"] - (auroc["A"] - auroc["A_restricted"]))
                         <= 1e-9,
                         "%s delta_select != A - A_restricted" % cid)
                _require(abs(di["value"] - (auroc["A_restricted"] - auroc["B"]))
                         <= 1e-9,
                         "%s delta_images != A_restricted - B" % cid)
                _require(abs(dt["value"] - (auroc["B"] - auroc["C"])) <= 1e-9,
                         "%s delta_train != B - C" % cid)
                _require(abs(vals["identity_estimate"]["value"] - ds["value"])
                         <= 1e-9,
                         "%s identity_estimate != delta_select" % cid)
                _require(vals["identity_residual"]["value"]
                         <= vals["identity_tolerance"]["value"],
                         "%s mechanism identity residual exceeds tolerance" % cid)
                _require(vals["identity_applicable"]["value"] is True,
                         "%s mechanism identity not applicable" % cid)
                ac = dig(o, "arm_counts")
                if ref_arm_counts is None:
                    ref_arm_counts = ac
                    ref_src = src
                else:
                    _require(ac == ref_arm_counts,
                             "%s arm_counts differ from reference config" % cid)
                rows.append({
                    "config_id": cid,
                    "backbone": bb,
                    "salt": salt,
                    "pooling": pooling,
                    "labels": _config_labels(bb, salt),
                    "values": vals,
                })

    cohort = {}
    for arm in ARMS:
        cohort[arm] = {}
        for field in ("n_patients", "n_positive_patients",
                      "n_negative_patients", "n_images"):
            cohort[arm][field] = _tag_int(
                dig(ref_arm_counts, "%s.%s" % (arm, field)), ref_src,
                "arm_counts.%s.%s" % (arm, field))

    ci_rows = []
    for bb in BACKBONES:
        for pooling in POOLINGS:
            b = data["bootstrap"][(bb, pooling)]
            o = b["obj"]
            src = _src(b)
            hands = {}
            for est in DELTA_ESTIMANDS:
                e = dig(o, "estimands.%s" % est)
                pt = _tag(dig(e, "point"), src, "estimands.%s.point" % est)
                lo = _tag(dig(e, "ci.0"), src, "estimands.%s.ci.0" % est)
                hi = _tag(dig(e, "ci.1"), src, "estimands.%s.ci.1" % est)
                _require(lo["value"] <= pt["value"] <= hi["value"],
                         "%s %s %s point outside protocol CI"
                         % (bb, pooling, est))
                hands[est] = {
                    "point": pt, "ci_low": lo, "ci_high": hi,
                    "n_used": _tag_int(dig(e, "n_used"), src,
                                       "estimands.%s.n_used" % est),
                    "n_dropped": _tag_int(dig(e, "n_dropped"), src,
                                          "estimands.%s.n_dropped" % est),
                }
            labels = []
            if bb == SUPPLEMENTARY_BACKBONE:
                labels.append(SUPP_LABEL)
            ci_rows.append({"backbone": bb, "pooling": pooling,
                            "labels": labels, "estimands": hands})

    return {
        **_banners(),
        "table_id": "full_grid",
        "definition": (
            "All 4 backbones x 2 poolings x 11 partitions (10 pre-specified "
            "p0-split partitions + b3-fold). No cell omitted. b3-fold is "
            "SEEN, excluded from primary. dinov2cx11 is supplementary "
            "(seen-pipeline). Protocol 95% CI rows come from the "
            "protocol_bootstrap JSONs (mean over p0-split-01..10)."
        ),
        "configs": rows,
        "protocol_ci": ci_rows,
        "cohort_counts": cohort,
    }


def build_duplicates_table(data):
    rows = []
    for cid in DUP_CELL_IDS:
        cell = data["dup"][cid]
        o = cell["obj"]
        src = _src(cell)
        vals = {}
        for arm in ARMS:
            vals["auroc_%s" % arm] = _tag(
                dig(o, "arms.%s.auroc" % arm), src, "arms.%s.auroc" % arm)
        vals["delta_select"] = _tag(
            dig(o, "primary_delta_select.point"), src,
            "primary_delta_select.point")
        vals["delta_images"] = _tag(
            dig(o, "secondary_deltas.delta_images.point"), src,
            "secondary_deltas.delta_images.point")
        vals["delta_train"] = _tag(
            dig(o, "secondary_deltas.delta_train.point"), src,
            "secondary_deltas.delta_train.point")
        for field in DUP_CELL_FIELDS:
            vals[field] = _tag_int(dig(o, "cohort_counts.%s" % field), src,
                                   "cohort_counts.%s" % field)
        auroc = {arm: vals["auroc_%s" % arm]["value"] for arm in ARMS}
        _require(abs(vals["delta_select"]["value"]
                     - (auroc["A"] - auroc["A_restricted"])) <= 1e-9,
                 "%s delta_select != A - A_restricted" % cid)
        _require(abs(vals["delta_images"]["value"]
                     - (auroc["A_restricted"] - auroc["B"])) <= 1e-9,
                 "%s delta_images != A_restricted - B" % cid)
        _require(abs(vals["delta_train"]["value"]
                     - (auroc["B"] - auroc["C"])) <= 1e-9,
                 "%s delta_train != B - C" % cid)
        rows.append({
            "cell_id": cid,
            "analysis": dig(o, "analysis"),
            "backbone": dig(o, "backbone"),
            "threshold": _tag_int(dig(o, "threshold"), src, "threshold"),
            "pooling": dig(o, "pooling"),
            "salt": dig(o, "salt"),
            "ci_note": DUP_CI_NOTE,
            "values": vals,
        })
    _require(len(rows) == N_DUP_CELLS,
             "duplicate table must contain %d cells" % N_DUP_CELLS)
    return {
        **_banners(),
        "table_id": "duplicate_analyses",
        "definition": (
            "Duplicate sensitivity analyses on partition p0-split-01: "
            "group-aware and duplicate-collapsed x 3 protocol backbones x "
            "pHash thresholds 6/8/10 x 2 poolings = 36 cells (18 per "
            "pooling). " + DUP_CI_NOTE + "."
        ),
        "cells": rows,
        "ci_note": DUP_CI_NOTE,
    }


def build_negatives_table(data):
    neg = data["neg"]
    o = neg["obj"]
    src = _src(neg)
    return {
        **_banners(),
        "table_id": "negatives_description",
        "definition": (
            "Negative-class composition kept vs removed by biopsy "
            "restriction (descriptive only; corrected Fitzpatrick mapping, "
            "age-inconsistency count, image size per patient, device "
            "fields)."
        ),
        "source_path": neg["path"],
        "source_sha256": neg["sha256"],
        "task": "p0-fix1-t8",
        "groups_order": dig(o, "groups_order"),
        "tables_present": dig(o, "tables_present"),
        "tables": _tag_tree(dig(o, "tables"), src, "tables"),
        "cohort": _tag_tree(dig(o, "cohort"), src, "cohort"),
        "definitions": _tag_tree(dig(o, "definitions"), src, "definitions"),
    }


def build_tables(data):
    return {
        **_banners(),
        "task": TASK_ID,
        "protocol_sha256": PROTOCOL_SHA256,
        "generated_utc": utc_now(),
        "primary": build_primary_table(data),
        "grid": build_grid_table(data),
        "duplicates": build_duplicates_table(data),
        "negatives_description": build_negatives_table(data),
    }


# --------------------------------------------------------------------------- #
# Figure data (traced)
# --------------------------------------------------------------------------- #
def build_figure_data(data):
    # ---------------- Figure 1: primary + partition split ---------------- #
    f1 = Tracer()
    b = data["bootstrap"][("dinov2ref", "max")]
    bo = b["obj"]
    bsrc = _src(b)
    est_payload = {}
    for est in DELTA_ESTIMANDS:
        e = dig(bo, "estimands.%s" % est)
        pt = f1.raw("primary.%s.point" % est, dig(e, "point"), bsrc,
                    "estimands.%s.point" % est)
        ci = f1.raw("primary.%s.ci" % est, dig(e, "ci"), bsrc,
                    "estimands.%s.ci" % est)
        _require(ci[0] <= pt <= ci[1],
                 "fig1 primary %s point outside protocol CI" % est)
        est_payload[est] = {"point": pt, "ci": ci}

    pp = dig(bo, "estimands.delta_select.per_partition_point")
    part_payload = []
    sign_srcs = []
    for salt in PRESPECIFIED_SALTS:
        pt = f1.raw("partition.%s.delta_select" % salt, pp[salt], bsrc,
                    "estimands.delta_select.per_partition_point.%s" % salt)
        part_payload.append({"salt": salt, "label": "pre-specified",
                             "point": pt})
        sign_srcs.append({"source_path": bsrc["path"],
                          "source_sha256": bsrc["sha256"],
                          "json_path": "estimands.delta_select."
                                       "per_partition_point.%s" % salt,
                          "value": pt})
    n_pos_pre = sum(1 for s in PRESPECIFIED_SALTS if float(pp[s]) > 0)
    f1.derived_value(
        "positive pre-specified partitions, delta_select", n_pos_pre,
        "count(estimands.delta_select.per_partition_point > 0) over "
        "p0-split-01..10", sign_srcs)

    seen_cfg = data["grid"]["dinov2ref"][SEEN_SALT]["max"]
    csrc = _src(seen_cfg)
    seen_pt = f1.raw("partition.b3-fold.delta_select",
                     dig(seen_cfg["obj"], "primary_delta_select.point"), csrc,
                     "primary_delta_select.point")
    part_payload.append({"salt": SEEN_SALT, "label": SEEN_LABEL,
                         "point": seen_pt})

    three = {}
    for pooling in POOLINGS:
        signs = {}
        npos = 0
        srcs = []
        for bb in PROTOCOL_BACKBONES:
            sb = data["bootstrap"][(bb, pooling)]
            ssrc = _src(sb)
            pt = f1.raw("three_backbone.%s.%s.point" % (bb, pooling),
                        dig(sb["obj"], "estimands.delta_select.point"), ssrc,
                        "estimands.delta_select.point")
            signs[bb] = {"point": pt, "sign": _sign_string(pt)}
            if pt > 0:
                npos += 1
            srcs.append({"source_path": ssrc["path"],
                         "source_sha256": ssrc["sha256"],
                         "json_path": "estimands.delta_select.point",
                         "value": pt})
        three[pooling] = {"signs": signs, "n_pos": int(npos)}
        f1.derived_value(
            "backbones with positive mean delta_select, pooling=%s" % pooling,
            npos,
            "count(protocol backbones with estimands.delta_select.point > 0) "
            "out of 3, pooling=%s" % pooling, srcs)

    f1_payload = {
        "estimands": est_payload,
        "partitions": part_payload,
        "sign_pos_10": int(n_pos_pre),
        "three_backbone": three,
    }
    f1_payload["headline"] = (
        "Primary: DINOv2-B/14 reference x max pooling, mean over the 10 "
        "pre-specified p0-split partitions.\n"
        "Delta_select = %.4f (protocol 95%% CI %.4f to %.4f); "
        "positive in %d/10 pre-specified partitions.\n"
        "3 protocol backbones with mean Delta_select > 0 (max pooling): "
        "%d/3. b3-fold: SEEN, excluded from primary; "
        "dinov2cx11: supplementary (seen-pipeline)."
        % (est_payload["delta_select"]["point"],
           est_payload["delta_select"]["ci"][0],
           est_payload["delta_select"]["ci"][1],
           n_pos_pre, three["max"]["n_pos"])
    )

    # ---------------- Figure 2: backbones x poolings ---------------- #
    f2 = Tracer()
    rows2 = []
    signs2 = {}
    for bb in BACKBONES:
        for pooling in POOLINGS:
            sb = data["bootstrap"][(bb, pooling)]
            ssrc = _src(sb)
            pt = f2.raw("row.%s.%s.point" % (bb, pooling),
                        dig(sb["obj"], "estimands.delta_select.point"), ssrc,
                        "estimands.delta_select.point")
            ci = f2.raw("row.%s.%s.ci" % (bb, pooling),
                        dig(sb["obj"], "estimands.delta_select.ci"), ssrc,
                        "estimands.delta_select.ci")
            _require(ci[0] <= pt <= ci[1],
                     "fig2 %s %s point outside protocol CI" % (bb, pooling))
            rows2.append({
                "backbone": bb,
                "pooling": pooling,
                "label": BACKBONE_LABELS[bb],
                "supplementary": bb == SUPPLEMENTARY_BACKBONE,
                "point": pt,
                "ci": ci,
            })
    for pooling in POOLINGS:
        sgn = {}
        npos = 0
        srcs = []
        for bb in PROTOCOL_BACKBONES:
            row = [r for r in rows2
                   if r["backbone"] == bb and r["pooling"] == pooling][0]
            sgn[bb] = _sign_string(row["point"])
            if row["point"] > 0:
                npos += 1
            sb = data["bootstrap"][(bb, pooling)]
            srcs.append({"source_path": sb["path"],
                         "source_sha256": sb["sha256"],
                         "json_path": "estimands.delta_select.point",
                         "value": row["point"]})
        signs2[pooling] = {"signs": sgn, "n_pos": int(npos)}
        f2.derived_value(
            "3-backbone positive mean delta_select, pooling=%s" % pooling,
            npos,
            "count(protocol backbones with mean delta_select point > 0) "
            "out of 3, pooling=%s" % pooling, srcs)

    f2_payload = {"rows": rows2, "signs": signs2}

    # ---------------- Figure 3: duplicate analyses ---------------- #
    f3 = Tracer()
    cells3 = []
    for cid in DUP_CELL_IDS:
        cell = data["dup"][cid]
        o = cell["obj"]
        src = _src(cell)
        pt = f3.raw("cell.%s.delta_select" % cid,
                    dig(o, "primary_delta_select.point"), src,
                    "primary_delta_select.point")
        cells3.append({
            "cell_id": cid,
            "analysis": dig(o, "analysis"),
            "backbone": dig(o, "backbone"),
            "threshold": int(dig(o, "threshold")),
            "pooling": dig(o, "pooling"),
            "delta_select": pt,
        })
    f3_payload = {"cells": cells3, "ci_note": DUP_CI_NOTE}

    return {
        "fig1": {"payload": f1_payload, "trace": f1.items,
                 "derived": f1.derived},
        "fig2": {"payload": f2_payload, "trace": f2.items,
                 "derived": f2.derived},
        "fig3": {"payload": f3_payload, "trace": f3.items,
                 "derived": f3.derived},
    }


# --------------------------------------------------------------------------- #
# Figure drawing
# --------------------------------------------------------------------------- #
def _footer(fig, y=0.006):
    fig.text(0.005, y + 0.030, "Protocol: " + PROTOCOL_BANNER, fontsize=8.5,
             fontweight="bold", ha="left", va="bottom", color="#1f3b5c")
    fig.text(0.005, y + 0.015, "Banner: " + BANNER, fontsize=8.5,
             fontweight="bold", ha="left", va="bottom", color="#7a1f1f")
    fig.text(0.995, y + 0.015, "Stamp: " + STAMP, fontsize=8.5,
             fontweight="bold", ha="right", va="bottom", color="#7a1f1f")
    fig.text(0.005, y,
             "Status labels: b3-fold = SEEN, excluded from primary  |  "
             "dinov2cx11 = supplementary (seen-pipeline)",
             fontsize=8.0, ha="left", va="bottom", color="#444444")


def draw_fig1(payload, title):
    p = payload
    fig = plt.figure(figsize=(13.5, 8.4))
    ax1 = fig.add_axes([0.075, 0.17, 0.36, 0.68])
    ax2 = fig.add_axes([0.51, 0.17, 0.46, 0.68])

    est_labels = {"delta_select": "Delta_select\n(A - A-restricted)",
                  "delta_images": "Delta_images\n(A-restricted - B)",
                  "delta_train": "Delta_train\n(B - C)"}
    ests = list(DELTA_ESTIMANDS)
    x = np.arange(len(ests), dtype=float)
    y = [p["estimands"][e]["point"] for e in ests]
    lo = [p["estimands"][e]["ci"][0] for e in ests]
    hi = [p["estimands"][e]["ci"][1] for e in ests]
    yerr = [[y[i] - lo[i] for i in range(len(ests))],
            [hi[i] - y[i] for i in range(len(ests))]]
    ax1.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax1.errorbar(x, y, yerr=yerr, fmt="o", color="#1f4e79",
                 ecolor="#1f4e79", elinewidth=1.8, capsize=5,
                 markersize=8, zorder=3)
    for xi, yi in zip(x, y):
        ax1.annotate("%.3f" % yi, (xi, yi), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([est_labels[e] for e in ests], fontsize=8.5)
    ax1.set_ylabel("Protocol estimate (95% CI), mean over 10 partitions")
    ax1.set_title("Primary (dinov2ref x max pooling): protocol estimates\n"
                  "mean over p0-split-01..10; b3-fold excluded",
                  fontsize=10)
    all_lo = min(lo)
    all_hi = max(hi)
    pad = max(0.005, (all_hi - all_lo) * 0.35)
    ax1.set_ylim(all_lo - pad, all_hi + pad)
    ax1.grid(axis="y", alpha=0.25)

    parts = p["partitions"]
    xs = np.arange(len(parts), dtype=float)
    pts = [q["point"] for q in parts]
    pre_idx = [i for i, q in enumerate(parts) if q["label"] != SEEN_LABEL]
    seen_idx = [i for i, q in enumerate(parts) if q["label"] == SEEN_LABEL]
    ax2.axvspan(-0.5, 0.5, color="#d9d9d9", alpha=0.0, zorder=0)
    if seen_idx:
        s = seen_idx[0]
        ax2.axvspan(s - 0.5, s + 0.5, color="#d9d9d9", alpha=0.65, zorder=0)
        ax2.axvline(s - 0.5, color="#666666", linewidth=1.0,
                    linestyle=":", zorder=1)
    ax2.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax2.plot([xs[i] for i in pre_idx], [pts[i] for i in pre_idx],
             "o", color="#1f4e79", markersize=7, zorder=3,
             label="pre-specified partitions")
    if seen_idx:
        ax2.plot([xs[i] for i in seen_idx], [pts[i] for i in seen_idx],
                 "s", color="#8c1c13", markersize=8, zorder=3,
                 label="b3-fold (SEEN, excluded from primary)")
        for i in seen_idx:
            ax2.annotate("SEEN, excluded\nfrom primary", (xs[i], pts[i]),
                         textcoords="offset points", xytext=(-8, 14),
                         ha="center", fontsize=8, color="#8c1c13",
                         fontweight="bold")
    for i in pre_idx:
        ax2.annotate("%.3f" % pts[i], (xs[i], pts[i]),
                     textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([q["salt"] for q in parts], fontsize=8.2,
                        rotation=35, ha="right")
    ax2.set_ylabel("Delta_select (point estimate; single partition)")
    ax2.set_title("Per-partition Delta_select (dinov2ref x max pooling)\n"
                  "positive pre-specified partitions: %d/10"
                  % p["sign_pos_10"], fontsize=10)
    span_lo = min(min(pts), 0.0)
    span_hi = max(max(pts), 0.0)
    pad2 = max(0.005, (span_hi - span_lo) * 0.35)
    ax2.set_ylim(span_lo - pad2, span_hi + pad2)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right", frameon=False)

    fig.suptitle(
        "Figure 1. Primary Delta_select (mean over 10 pre-specified "
        "partitions) and per-partition split",
        fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.005, 0.925, p["headline"], fontsize=8.0, ha="left", va="top",
             linespacing=1.35)
    _footer(fig, y=0.006)
    return fig


def draw_fig2(payload, title):
    p = payload
    rows = p["rows"]
    fig, ax = plt.subplots(figsize=(13.0, 8.4))
    fig.subplots_adjust(left=0.30, right=0.965, top=0.80, bottom=0.175)

    # rows are ordered dinov2ref(max,mean), clip, convnext, cx11 (supp.)
    n = len(rows)
    ys = [n - 1 - i for i in range(n)]
    supp_ys = [ys[i] for i, r in enumerate(rows) if r["supplementary"]]
    if supp_ys:
        ax.axhspan(min(supp_ys) - 0.45, max(supp_ys) + 0.45, color="#e6e6e6",
                   alpha=0.7, zorder=0)
        ax.text(0.985, (min(supp_ys) + max(supp_ys)) / 2.0,
                "supplementary\n(seen-pipeline)", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5, fontweight="bold",
                color="#555555")
    markers = {"max": "o", "mean": "s"}
    colors = {"max": "#1f4e79", "mean": "#b35c00"}
    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    for y, r in zip(ys, rows):
        pt = r["point"]
        lo, hi = r["ci"]
        c = colors[r["pooling"]]
        ax.errorbar([pt], [y], xerr=[[pt - lo], [hi - pt]],
                    fmt=markers[r["pooling"]], color=c, ecolor=c,
                    elinewidth=1.6, capsize=4.5, markersize=7, zorder=3)
        ax.annotate("%.4f [%.4f, %.4f]" % (pt, lo, hi), (pt, y),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8)
    ylabels = []
    for r in rows:
        suffix = "  [supplementary (seen-pipeline)]" if r["supplementary"] else ""
        ylabels.append("%s | %s%s" % (r["label"], r["pooling"], suffix))
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    all_lo = min(min(r["ci"]) for r in rows)
    all_hi = max(max(r["ci"]) for r in rows)
    pad = max(0.005, (all_hi - all_lo) * 0.15)
    ax.set_xlim(min(0.0, all_lo) - pad, max(0.0, all_hi) + pad)
    ax.set_xlabel("Delta_select: mean over 10 p0-split partitions "
                  "(protocol 95% CI)")
    ax.grid(axis="x", alpha=0.25)
    s_max = p["signs"]["max"]
    s_mean = p["signs"]["mean"]
    sub = ("3 protocol backbones (max pooling): mean Delta_select signs "
           "dinov2ref %s, clip %s, convnext %s (%d/3 > 0); "
           "mean pooling: %d/3 > 0.\n"
           "b3-fold: SEEN, excluded from primary; "
           "dinov2cx11: supplementary (seen-pipeline)."
           % (s_max["signs"]["dinov2ref"], s_max["signs"]["clip"],
              s_max["signs"]["convnext"], s_max["n_pos"], s_mean["n_pos"]))
    fig.text(0.005, 0.90, sub, fontsize=8.3, ha="left", va="top",
             linespacing=1.35)
    fig.suptitle(
        "Figure 2. Delta_select across backbones x poolings "
        "(protocol 95% CI, mean over p0-split-01..10)",
        fontsize=13, fontweight="bold", y=0.975)
    _footer(fig, y=0.006)
    return fig


def draw_fig3(payload, title):
    p = payload
    cells = p["cells"]
    analyses = list(DUP_ANALYSES)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 8.6), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.80, bottom=0.17,
                        wspace=0.12)
    markers = {"max": "o", "mean": "s"}
    colors = {"max": "#1f4e79", "mean": "#b35c00"}
    xlo = min(cell["delta_select"] for cell in cells)
    xhi = max(cell["delta_select"] for cell in cells)
    pad = max(0.005, (xhi - xlo) * 0.15)
    for ax, analysis in zip(axes, analyses):
        sub = [c for c in cells if c["analysis"] == analysis]
        groups = []
        for bb in DUP_BACKBONES:
            for thr in DUP_THRESHOLDS:
                groups.append((bb, thr))
        ys = list(range(len(groups)))[::-1]
        ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--",
                   zorder=1)
        for y, (bb, thr) in zip(ys, groups):
            for pooling in POOLINGS:
                match = [c for c in sub if c["backbone"] == bb
                         and c["threshold"] == thr and c["pooling"] == pooling]
                _require(len(match) == 1,
                         "fig3 missing cell for %s %s %s %s"
                         % (analysis, bb, thr, pooling))
                val = match[0]["delta_select"]
                ax.plot([val], [y], markers[pooling], color=colors[pooling],
                        markersize=7, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(["%s | t=%d" % (BACKBONE_LABELS[bb], thr)
                            for bb, thr in groups], fontsize=8.5)
        ax.set_xlim(min(0.0, xlo) - pad, max(0.0, xhi) + pad)
        ax.set_xlabel("Delta_select (point estimate only; %s)" % p["ci_note"])
        ax.set_title("%s (p0-split-01)" % analysis.replace("_", " "),
                     fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    handles = [plt.Line2D([], [], marker=markers[pl], linestyle="",
                          color=colors[pl], markersize=7, label=pl)
               for pl in POOLINGS]
    axes[-1].legend(handles=handles, fontsize=8.5, loc="lower right",
                    frameon=False)
    fig.suptitle(
        "Figure 3. Duplicate analyses: Delta_select across analyses, "
        "backbones, pHash thresholds and poolings",
        fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.005, 0.925,
             "Supplementary robustness (duplicate analyses, single partition "
             "p0-split-01; CI %s). Not part of the primary estimate.\n"
             "b3-fold: SEEN, excluded from primary  |  "
             "dinov2cx11: supplementary (seen-pipeline)"
             % p["ci_note"],
             fontsize=8.3, ha="left", va="top", linespacing=1.35)
    _footer(fig, y=0.006)
    return fig


def _save_figure(fig, stem, figures_dir, title):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / ("%s.pdf" % stem)
    png_path = figures_dir / ("%s.png" % stem)
    meta = {
        "Title": title,
        "Subject": "Protocol: %s | Banner: %s | Stamp: %s"
                   % (PROTOCOL_BANNER, BANNER, STAMP),
        "Author": "p0-fix1-t10 (medcv Paper 0)",
        "Creator": "scripts/paper0/rob/t10_figures.py",
        "Keywords": "EXPLORATORY; RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED; "
                    "SEEN, excluded from primary; supplementary (seen-pipeline)",
    }
    fig.savefig(pdf_path, format="pdf", metadata=meta)
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    out = {}
    for key, p in (("pdf", pdf_path), ("png", png_path)):
        b = p.read_bytes()
        _require(len(b) > 0, "empty figure output %s" % display_path(p))
        out[key] = {
            "path": display_path(p),
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
        }
    return out


# --------------------------------------------------------------------------- #
# tables.md rendering
# --------------------------------------------------------------------------- #
def _fmt_val(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "n/a"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.6g" % v
    return str(v)


def _tv(node):
    if isinstance(node, dict) and "value" in node:
        return node["value"]
    return node


def _at(obj, *keys):
    cur = obj
    for k in keys:
        cur = cur[k]
    return cur


def _atv(obj, *keys):
    return _tv(_at(obj, *keys))


def _md_esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _src_str(path, sha):
    return "`%s` sha256:`%s`" % (path, sha)


def _md_table(headers, rows):
    lines = ["| " + " | ".join(_md_esc(h) for h in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_md_esc(c) for c in r) + " |")
    return lines


def _marker_line():
    return ("_%s_ | _%s_ | _%s_"
            % (PROTOCOL_BANNER, BANNER, STAMP))


def _row_src(values):
    for v in values.values():
        if isinstance(v, dict) and "source_path" in v:
            return _src_str(v["source_path"], v["source_sha256"])
    for v in values.values():
        if (isinstance(v, dict) and "sources" in v and v["sources"]):
            s = v["sources"][0]
            return _src_str(s["source_path"], s["source_sha256"])
    return "n/a"


def _md_primary(t):
    P = t["primary"]
    lines = ["## 1. Primary table (DINOv2-B/14 reference `dinov2ref` x max pooling)",
             "", _marker_line(), "",
             P["definition"], ""]
    meta = P["bootstrap_meta"]
    rows = []
    for k in ("seed", "n_draws", "alpha", "n_patients_full",
              "n_patients_restricted"):
        tag = meta[k]
        rows.append([k, _fmt_val(tag["value"]),
                     _src_str(tag["source_path"], tag["source_sha256"])])
    lines += ["### 1.1 Protocol bootstrap metadata", ""]
    lines += _md_table(["field", "value", "Source"], rows)
    lines += ["", "### 1.2 Protocol estimates (mean over the 10 pre-specified partitions)",
              ""]
    rows = []
    for est in DELTA_ESTIMANDS:
        e = P["estimands"][est]
        rows.append([
            est, _fmt_val(e["point"]["value"]),
            _fmt_val(e["ci_low"]["value"]), _fmt_val(e["ci_high"]["value"]),
            _fmt_val(e["n_used"]["value"]), _fmt_val(e["n_dropped"]["value"]),
            "%s / 10" % _fmt_val(e["sign_count_positive"]["value"]),
            "%s / 10" % _fmt_val(e["sign_count_negative"]["value"]),
            _src_str(e["point"]["source_path"], e["point"]["source_sha256"]),
        ])
    lines += _md_table(
        ["estimand", "point", "CI low", "CI high", "n_used", "n_dropped",
         "positive partitions", "negative partitions", "Source"], rows)
    lines += ["", "### 1.3 Per-partition points (pre-specified p0-split-01..10)",
              ""]
    rows = []
    for row in P["per_partition"]:
        vals = {est: row[est] for est in DELTA_ESTIMANDS}
        rows.append([row["salt"], row["label"],
                     _fmt_val(vals["delta_select"]["value"]),
                     _fmt_val(vals["delta_images"]["value"]),
                     _fmt_val(vals["delta_train"]["value"]),
                     _row_src(vals)])
    lines += _md_table(["salt", "label", "Delta_select", "Delta_images",
                        "Delta_train", "Source"], rows)
    lines += ["", "### 1.4 b3-fold partition (%s; not used in the primary "
              "estimate)" % SEEN_LABEL, ""]
    b3 = P["b3_fold_seen"]
    pts = b3["points"]
    rows = [[b3["salt"], b3["label"],
             _fmt_val(pts["delta_select"]["value"]),
             _fmt_val(pts["delta_images"]["value"]),
             _fmt_val(pts["delta_train"]["value"]),
             _row_src(pts)]]
    lines += _md_table(["salt", "label", "Delta_select", "Delta_images",
                        "Delta_train", "Source"], rows)
    lines += ["", "### 1.5 Three-backbone mean signs (from the bootstrap JSONs; "
              "3 protocol backbones)", ""]
    rows = []
    three = P["three_backbone_mean_signs"]
    for pooling in ("max", "mean"):
        block = three[pooling]
        for bb in PROTOCOL_BACKBONES:
            s = block["signs"][bb]
            rows.append([pooling, bb, _fmt_val(s["point"]["value"]), s["sign"],
                         _src_str(s["point"]["source_path"],
                                  s["point"]["source_sha256"])])
    lines += _md_table(["pooling", "backbone", "mean Delta_select point",
                        "sign", "Source"], rows)
    tr = three["max"]
    lines += ["",
              "3-backbone sign summary (max pooling): %s / 3 protocol "
              "backbones positive; (mean pooling): %s / 3 positive. "
              "Primary pooling = max. %s"
              % (_fmt_val(tr["n_positive"]["value"]),
                 _fmt_val(three["mean"]["n_positive"]["value"]),
                 P["supplementary_note"]), ""]
    return lines


def _md_grid(t):
    G = t["grid"]
    lines = ["## 2. Full grid table (all 4 backbones x 2 poolings x 11 "
             "partitions = 88 configs; no cell omitted)", "",
             _marker_line(), "", G["definition"], ""]
    lines += ["### 2.1 Arm AUROCs, Delta_s and mechanism identity residual (88 configs)",
              ""]
    rows = []
    for r in G["configs"]:
        v = r["values"]
        rows.append([
            r["config_id"], r["backbone"], r["salt"], r["pooling"],
            "; ".join(r["labels"]),
            _fmt_val(v["auroc_A"]["value"]), _fmt_val(v["auroc_B"]["value"]),
            _fmt_val(v["auroc_C"]["value"]),
            _fmt_val(v["auroc_A_restricted"]["value"]),
            _fmt_val(v["delta_select"]["value"]),
            _fmt_val(v["delta_images"]["value"]),
            _fmt_val(v["delta_train"]["value"]),
            _fmt_val(v["identity_residual"]["value"]),
            _fmt_val(v["identity_tolerance"]["value"]),
            _fmt_val(v["identity_estimate"]["value"]),
            _row_src(v)])
    lines += _md_table(
        ["config_id", "backbone", "salt", "pooling", "labels", "AUROC A",
         "AUROC B", "AUROC C", "AUROC A-restricted", "Delta_select",
         "Delta_images", "Delta_train", "identity residual",
         "identity tolerance", "identity estimate", "Source"], rows)

    lines += ["", "### 2.2 Sensitivity at target specificity 0.90 "
              "(90th-percentile threshold rule) and achieved specificity", ""]
    rows = []
    for r in G["configs"]:
        v = r["values"]
        rows.append([
            r["config_id"], r["pooling"],
            _fmt_val(v["sensitivity_A"]["value"]),
            _fmt_val(v["specificity_A"]["value"]),
            _fmt_val(v["sensitivity_B"]["value"]),
            _fmt_val(v["specificity_B"]["value"]),
            _fmt_val(v["sensitivity_C"]["value"]),
            _fmt_val(v["specificity_C"]["value"]),
            _fmt_val(v["sensitivity_A_restricted"]["value"]),
            _fmt_val(v["specificity_A_restricted"]["value"]),
            _row_src(v)])
    lines += _md_table(
        ["config_id", "pooling", "sens A", "spec A", "sens B", "spec B",
         "sens C", "spec C", "sens A-restricted", "spec A-restricted",
         "Source"], rows)

    lines += ["", "### 2.3 Calibration slope (primary) and intercept "
              "(descriptive), per arm", ""]
    rows = []
    for r in G["configs"]:
        v = r["values"]
        rows.append([
            r["config_id"], r["pooling"],
            _fmt_val(v["calibration_slope_A"]["value"]),
            _fmt_val(v["calibration_intercept_A"]["value"]),
            _fmt_val(v["calibration_slope_B"]["value"]),
            _fmt_val(v["calibration_intercept_B"]["value"]),
            _fmt_val(v["calibration_slope_C"]["value"]),
            _fmt_val(v["calibration_intercept_C"]["value"]),
            _fmt_val(v["calibration_slope_A_restricted"]["value"]),
            _fmt_val(v["calibration_intercept_A_restricted"]["value"]),
            _row_src(v)])
    lines += _md_table(
        ["config_id", "pooling", "slope A", "intercept A", "slope B",
         "intercept B", "slope C", "intercept C", "slope A-restricted",
         "intercept A-restricted", "Source"], rows)

    lines += ["", "### 2.4 Protocol 95% CI rows (every backbone x pooling)", ""]
    for est in DELTA_ESTIMANDS:
        lines += ["", "#### %s" % est, ""]
        rows = []
        for r in G["protocol_ci"]:
            e = r["estimands"][est]
            rows.append([r["backbone"], r["pooling"],
                         "; ".join(r["labels"]) if r["labels"] else "pre-specified",
                         _fmt_val(e["point"]["value"]),
                         _fmt_val(e["ci_low"]["value"]),
                         _fmt_val(e["ci_high"]["value"]),
                         _fmt_val(e["n_used"]["value"]),
                         _fmt_val(e["n_dropped"]["value"]),
                         _src_str(e["point"]["source_path"],
                                  e["point"]["source_sha256"])])
        lines += _md_table(["backbone", "pooling", "labels", "point",
                            "CI low", "CI high", "n_used", "n_dropped",
                            "Source"], rows)

    lines += ["", "### 2.5 Cohort counts (arms; identical across all 88 configs)",
              ""]
    rows = []
    for arm in ARMS:
        c = G["cohort_counts"][arm]
        rows.append([arm, _fmt_val(c["n_patients"]["value"]),
                     _fmt_val(c["n_positive_patients"]["value"]),
                     _fmt_val(c["n_negative_patients"]["value"]),
                     _fmt_val(c["n_images"]["value"]),
                     _row_src(c)])
    lines += _md_table(["arm", "n_patients", "n_positive_patients",
                        "n_negative_patients", "n_images", "Source"], rows)
    return lines


def _md_duplicates(t):
    D = t["duplicates"]
    lines = ["## 3. Duplicate analyses table (36 cells: 18 cells x 2 poolings)",
             "", _marker_line(), "", D["definition"], ""]
    lines += ["### 3.1 Arm AUROCs and Delta_s per cell", ""]
    rows = []
    for r in D["cells"]:
        v = r["values"]
        rows.append([
            r["cell_id"], r["analysis"], r["backbone"],
            _fmt_val(r["threshold"]["value"]), r["pooling"],
            _fmt_val(v["auroc_A"]["value"]), _fmt_val(v["auroc_B"]["value"]),
            _fmt_val(v["auroc_C"]["value"]),
            _fmt_val(v["auroc_A_restricted"]["value"]),
            _fmt_val(v["delta_select"]["value"]),
            _fmt_val(v["delta_images"]["value"]),
            _fmt_val(v["delta_train"]["value"]),
            r["ci_note"], _row_src(v)])
    lines += _md_table(
        ["cell_id", "analysis", "backbone", "threshold", "pooling", "AUROC A",
         "AUROC B", "AUROC C", "AUROC A-restricted", "Delta_select",
         "Delta_images", "Delta_train", "CI", "Source"], rows)
    lines += ["", "### 3.2 Cohort counts per cell and patients/images "
              "dropped in collapse", ""]
    rows = []
    for r in D["cells"]:
        v = r["values"]
        rows.append([
            r["cell_id"],
            _fmt_val(v["n_patients_before"]["value"]),
            _fmt_val(v["n_patients_after"]["value"]),
            _fmt_val(v["n_patients_dropped"]["value"]),
            _fmt_val(v["n_images_before"]["value"]),
            _fmt_val(v["n_images_after"]["value"]),
            _fmt_val(v["n_images_dropped"]["value"]),
            _fmt_val(v["n_collapse_groups"]["value"]),
            _fmt_val(v["n_images_in_collapse_groups"]["value"]),
            _fmt_val(v["n_patient_label_changes_vs_original_cohort"]["value"]),
            _row_src(v)])
    lines += _md_table(
        ["cell_id", "patients before", "patients after", "patients dropped",
         "images before", "images after", "images dropped",
         "collapse groups", "images in collapse groups",
         "label changes vs original cohort", "Source"], rows)
    return lines


def _md_negatives(t):
    N = t["negatives_description"]
    tree = N["tables"]
    path = N["source_path"]
    sha = N["source_sha256"]
    src = _src_str(path, sha)
    groups = N["groups_order"]
    lines = ["## 4. Negatives description table (corrected; fix1-t8)",
             "", _marker_line(), "", N["definition"], "",
             "Source file for every row below: " + src, ""]

    rows = []
    for g in groups:
        rows.append([g, _atv(tree, "age_band", "groups", g,
                             "inconsistent_count", "n"),
                     _atv(tree, "age_band", "groups", g,
                          "inconsistent_count", "denominator"),
                     _atv(tree, "age_band", "groups", g,
                          "inconsistent_count", "pct"), src])
    lines += ["### 4.1 Age-inconsistency count (kept vs removed)",
              ""]
    lines += _md_table(["group", "n inconsistent", "denominator", "pct",
                        "Source"], rows)

    lines += ["", "### 4.2 Cohort counts (fix1-t8)", ""]
    rows = []

    def flat(node, prefix=()):
        if isinstance(node, dict) and "value" in node and "source_path" in node:
            yield prefix, node
        elif isinstance(node, dict):
            for k, v in node.items():
                yield from flat(v, prefix + (str(k),))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                yield from flat(v, prefix + (str(i),))

    for pth, tag in flat(N["cohort"]):
        rows.append([".".join(pth), _fmt_val(tag["value"]), src])
    lines += _md_table(["cohort field", "value", "Source"], rows)

    lines += ["", "### 4.3 Diagnosis mix (image-level: groups x split x class)",
              ""]
    rows = []
    splits = ["all", "biopsied", "non_biopsied"]
    for g in groups:
        for sp in splits:
            for cls in _at(tree, "diagnosis_mix", "image_level", "groups",
                           g, sp, "by_class").keys():
                rows.append([
                    g, sp, cls,
                    _atv(tree, "diagnosis_mix", "image_level", "groups", g,
                         sp, "by_class", cls, "n"),
                    _atv(tree, "diagnosis_mix", "image_level", "groups", g,
                         sp, "by_class", cls, "pct"),
                    _atv(tree, "diagnosis_mix", "image_level", "groups", g,
                         sp, "n_images"),
                    src])
    lines += _md_table(["group", "split", "class", "n images", "pct",
                        "denominator images", "Source"], rows)

    lines += ["", "### 4.4 Diagnosis mix (patient-level; counts may overlap)",
              ""]
    rows = []
    for g in groups:
        for cls in _at(tree, "diagnosis_mix", "patient_level", "groups",
                       g, "by_class").keys():
            rows.append([
                g, cls,
                _atv(tree, "diagnosis_mix", "patient_level", "groups", g,
                     "by_class", cls, "n"),
                _atv(tree, "diagnosis_mix", "patient_level", "groups", g,
                     "by_class", cls, "pct"),
                _atv(tree, "diagnosis_mix", "patient_level", "groups", g,
                     "n_patients"),
                src])
    lines += _md_table(["group", "class", "n patients", "pct",
                        "denominator patients", "Source"], rows)

    lines += ["", "### 4.5 Age bands (kept vs removed vs all negatives)", ""]
    rows = []
    for g in groups:
        band_dict = _at(tree, "age_band", "groups", g, "by_band")
        for band in band_dict.keys():
            rows.append([
                g, band,
                _atv(tree, "age_band", "groups", g, "by_band", band, "n"),
                _atv(tree, "age_band", "groups", g, "by_band", band, "pct"),
                _atv(tree, "age_band", "groups", g, "denominator"), src])
    lines += _md_table(["group", "age band", "n", "pct", "denominator",
                        "Source"], rows)

    lines += ["", "### 4.6 Fitzpatrick (corrected mapping)", ""]
    mapping = _at(tree, "fitzpatrick", "groups", groups[0], "mapping")
    rule = _tv(mapping.get("rule"))
    num_map = mapping.get("numeric_integral_to_roman", {})
    lines += ["Corrected mapping rule (from fix1-t8): " + str(rule), "",
              "Numeric integral code -> roman category: "
              + ", ".join("%s -> %s" % (k, v)
                          for k, v in num_map.items()), ""]
    rows = []
    for g in groups:
        for cat in _at(tree, "fitzpatrick", "groups", g, "by_category").keys():
            rows.append([
                g, cat,
                _atv(tree, "fitzpatrick", "groups", g, "by_category", cat,
                     "n"),
                _atv(tree, "fitzpatrick", "groups", g, "by_category", cat,
                     "pct"),
                _atv(tree, "fitzpatrick", "groups", g, "denominator"), src])
    lines += _md_table(["group", "Fitzpatrick category", "n", "pct",
                        "denominator", "Source"], rows)
    lines += ["", "#### Fitzpatrick raw code counts (all images and groups)",
              ""]
    rows = []
    for scope in ("all_images",):
        d = _at(tree, "fitzpatrick", "raw_code_counts", scope)
        for code in _at(d, "counts").keys():
            rows.append([scope, code, _atv(d, "counts", code, "n"),
                         _atv(d, "counts", code, "pct"),
                         _atv(d, "denominator"), src])
    for g in groups:
        d = _at(tree, "fitzpatrick", "raw_code_counts", "groups", g)
        for code in _at(d, "counts").keys():
            rows.append([g, code, _atv(d, "counts", code, "n"),
                         _atv(d, "counts", code, "pct"),
                         _atv(d, "denominator"), src])
    lines += _md_table(["scope", "raw code", "n", "pct", "denominator",
                        "Source"], rows)

    lines += ["", "### 4.7 Anatomical region (image-level)", ""]
    rows = []
    for g in groups:
        for sp in splits:
            reg = _at(tree, "region", "image_level", "groups", g, sp)
            for rg in _at(reg, "by_region").keys():
                rows.append([
                    g, sp, rg,
                    _atv(tree, "region", "image_level", "groups", g, sp,
                         "by_region", rg, "n"),
                    _atv(tree, "region", "image_level", "groups", g, sp,
                         "by_region", rg, "pct"),
                    _atv(tree, "region", "image_level", "groups", g, sp,
                         "n_images"), src])
    lines += _md_table(["group", "split", "region", "n images", "pct",
                        "denominator images", "Source"], rows)

    lines += ["", "### 4.8 Images per patient", ""]
    rows = []
    for g in groups:
        bins = _at(tree, "images_per_patient", "groups", g, "bins")
        for b in bins.keys():
            rows.append([
                g, b, _atv(bins, b, "n"), _atv(bins, b, "pct"),
                _atv(tree, "images_per_patient", "groups", g, "denominator"),
                src])
    lines += _md_table(["group", "images per patient bin", "n patients",
                        "pct", "denominator patients", "Source"], rows)
    rows = []
    for g in groups:
        d = _at(tree, "images_per_patient", "groups", g)
        for field in ("n_patients", "denominator", "min", "median", "mean",
                      "max", "n_images_total", "n_images_biopsied_total",
                      "n_images_non_biopsied_total"):
            rows.append([g, field, _fmt_val(_tv(_at(d, field))), src])
    lines += ["", "#### Images per patient summary", ""]
    lines += _md_table(["group", "statistic", "value", "Source"], rows)

    lines += ["", "### 4.9 Image size per patient (read from image headers)",
              ""]
    der = _at(tree, "image_size_per_patient", "derivation")
    rows = []
    for field in ("source", "width_column", "height_column",
                  "image_header_bytes_read", "images_opened_for_headers",
                  "n_duplicate_image_keys"):
        val = _tv(_at(der, field))
        rows.append([field, _fmt_val(val), src])
    lines += _md_table(["derivation field", "value", "Source"], rows)
    rows = []
    for g in groups:
        d = _at(tree, "image_size_per_patient", "groups", g)
        for field in ("n_patients", "n_images", "denominator",
                      "denominator_images"):
            rows.append([g, field, _fmt_val(_tv(_at(d, field))), src])
        for field in ("patients_one_size", "patients_mixed_sizes"):
            rows.append([g, field + ".n",
                         _fmt_val(_atv(d, field, "n")), src])
            rows.append([g, field + ".pct",
                         _fmt_val(_atv(d, field, "pct")), src])
        for field in ("min", "median", "mean", "max"):
            rows.append([g, "distinct_sizes_per_patient." + field,
                         _fmt_val(_atv(d, "distinct_sizes_per_patient", field)),
                         src])
        for dim in ("width", "height", "area_px"):
            for field in ("min", "median", "mean", "max"):
                rows.append([g, "size_distribution.%s.%s" % (dim, field),
                             _fmt_val(_atv(d, "size_distribution", dim, field)),
                             src])
        cs = _at(d, "common_sizes")
        for field in ("n_distinct_sizes", "n_images_covered",
                      "n_images_other_sizes", "n_other_sizes", "top_k"):
            rows.append([g, "common_sizes." + field,
                         _fmt_val(_tv(_at(cs, field))), src])
    lines += _md_table(["group", "field", "value", "Source"], rows)
    rows = []
    for g in groups:
        top = _at(tree, "image_size_per_patient", "groups", g,
                  "common_sizes", "top")
        for item in top:
            rows.append([g, _fmt_val(_tv(_at(item, "size"))),
                         _fmt_val(_atv(item, "n")),
                         _fmt_val(_atv(item, "pct")),
                         _fmt_val(_atv(item, "width")),
                         _fmt_val(_atv(item, "height")), src])
    lines += ["", "#### Image size most common (top sizes per group)", ""]
    lines += _md_table(["group", "size", "n images", "pct", "width", "height",
                        "Source"], rows)

    lines += ["", "### 4.10 Device fields", ""]
    dev = _at(tree, "image_size_device")
    rows = []
    for field in ("present", "status", "n_metadata_columns",
                  "matched_columns", "denominator"):
        val = _tv(_at(dev, field))
        if isinstance(val, list):
            val = ", ".join(str(x) for x in val) if val else "(none)"
        rows.append([field, _fmt_val(val), src])
    cand = _tv(_at(dev, "candidate_tokens_checked"))
    rows.append(["candidate_tokens_checked", ", ".join(cand), src])
    dfld = _at(dev, "device_fields")
    for field in ("present", "n_matched_columns", "matched_columns",
                  "denominator_all_images", "statement"):
        val = _tv(_at(dfld, field))
        if isinstance(val, list):
            val = ", ".join(str(x) for x in val) if val else "(none)"
        rows.append(["device_fields." + field, _fmt_val(val), src])
    lines += _md_table(["field", "value", "Source"], rows)
    lines.append("")
    return lines


def render_tables_md(tables):
    lines = [
        "# Paper 0 -- fix1 aggregate tables (p0-fix1-t10)",
        "",
        "_%s_" % PROTOCOL_BANNER,
        "",
        "_Banner: %s_" % BANNER,
        "",
        "_Stamp: %s_" % STAMP,
        "",
        "Task: `%s` | generated_utc: `%s` | protocol sha256: `%s`"
        % (tables["task"], tables["generated_utc"], tables["protocol_sha256"]),
        "",
        "Every table number is read from a verified aggregate JSON; each row's "
        "Source column gives the source file path and its sha256. `tables.json` "
        "carries the same tags per number (with JSON path). `b3-fold` is "
        "labelled \"SEEN, excluded from primary\" everywhere; `dinov2cx11` is "
        "labelled \"supplementary (seen-pipeline)\" everywhere.",
        "",
    ]
    lines += _md_primary(tables)
    lines.append("")
    lines += _md_grid(tables)
    lines.append("")
    lines += _md_duplicates(tables)
    lines.append("")
    lines += _md_negatives(tables)
    return "\n".join(lines) + "\n"


def _write_json_atomic(path, obj):
    path = Path(path)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))


def _write_text_atomic(path, text):
    path = Path(path)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))


def _build_notes(tables, inputs_manifest, fig_data, outputs):
    P = tables["primary"]
    E = P["estimands"]
    b3 = P["b3_fold_seen"]["points"]
    three = P["three_backbone_mean_signs"]
    G = tables["grid"]
    D = tables["duplicates"]
    N = tables["negatives_description"]
    lines = [
        "# p0-fix1-t10 -- aggregate tables and figures from fix1 outputs",
        "",
        "_%s_" % PROTOCOL_BANNER,
        "",
        "- Banner: `%s`" % BANNER,
        "- Stamp: `%s`" % STAMP,
        "- Task: `%s`" % TASK_ID,
        "- Generated (UTC): `%s`" % tables["generated_utc"],
        "- Platform: Mac, 0 compute, aggregate JSONs only (no per-patient "
        "rows, images, labels or metadata read).",
        "",
        "## Headline primary numbers (from the fix1 outputs)",
        "",
        "Primary = `dinov2ref` x max pooling, mean over `p0-split-01..10`; "
        "protocol 95%% CI (seed `%d`, %d draws); source `%s` sha256 `%s`."
        % (P["bootstrap_meta"]["seed"]["value"],
           P["bootstrap_meta"]["n_draws"]["value"],
           E["delta_select"]["point"]["source_path"],
           E["delta_select"]["point"]["source_sha256"]),
        "",
        "- Delta_select: point `%.6f`, 95%% CI [`%.6f`, `%.6f`], n_used `%d`, "
        "n_dropped `%d`, positive partitions `%d`/10, negative `%d`/10"
        % (E["delta_select"]["point"]["value"],
           E["delta_select"]["ci_low"]["value"],
           E["delta_select"]["ci_high"]["value"],
           E["delta_select"]["n_used"]["value"],
           E["delta_select"]["n_dropped"]["value"],
           E["delta_select"]["sign_count_positive"]["value"],
           E["delta_select"]["sign_count_negative"]["value"]),
        "- Delta_images: point `%.6f`, 95%% CI [`%.6f`, `%.6f`], n_used `%d`, "
        "n_dropped `%d`"
        % (E["delta_images"]["point"]["value"],
           E["delta_images"]["ci_low"]["value"],
           E["delta_images"]["ci_high"]["value"],
           E["delta_images"]["n_used"]["value"],
           E["delta_images"]["n_dropped"]["value"]),
        "- Delta_train: point `%.6f`, 95%% CI [`%.6f`, `%.6f`], n_used `%d`, "
        "n_dropped `%d`"
        % (E["delta_train"]["point"]["value"],
           E["delta_train"]["ci_low"]["value"],
           E["delta_train"]["ci_high"]["value"],
           E["delta_train"]["n_used"]["value"],
           E["delta_train"]["n_dropped"]["value"]),
        "- b3-fold (`%s`): Delta_select point `%.6f` (source `%s` sha256 "
        "`%s`); NOT included in any primary estimate."
        % (SEEN_LABEL, b3["delta_select"]["value"],
           b3["delta_select"]["source_path"],
           b3["delta_select"]["source_sha256"]),
        "- 3-backbone mean Delta_select signs (protocol backbones; max "
        "pooling): dinov2ref `%s`, clip `%s`, convnext `%s` (%d/3 positive); "
        "mean pooling: %d/3 positive."
        % (three["max"]["signs"]["dinov2ref"]["sign"],
           three["max"]["signs"]["clip"]["sign"],
           three["max"]["signs"]["convnext"]["sign"],
           three["max"]["n_positive"]["value"],
           three["mean"]["n_positive"]["value"]),
        "- `dinov2cx11` is supplementary (seen-pipeline) and excluded from "
        "the primary estimate and the 3-backbone sign summary.",
        "",
        "## Coverage",
        "",
        "- Full grid: %d configs in `tables.json` (`grid.configs`); all 4 "
        "backbones x 2 poolings x 11 partitions; no cell omitted."
        % len(G["configs"]),
        "- Protocol CI rows: %d (every backbone x pooling x 3 estimands)."
        % len(G["protocol_ci"]),
        "- Duplicate analyses: %d cells in `tables.json` (`duplicates.cells`); "
        "CI shown as \"%s\" (single partition p0-split-01)."
        % (len(D["cells"]), D["ci_note"]),
        "- Negatives description: 7 tables from fix1-t8; corrected "
        "Fitzpatrick mapping, age-inconsistency count, image size per "
        "patient (image headers), device fields present = `%s`."
        % _fmt_val(_atv(N["tables"], "image_size_device", "present")),
        "",
        "## Verification chain and inputs",
        "",
        "Pinned anchors (sha256 of each finalize file; mismatch refuses):",
        "",
    ]
    for task, rec in sorted(inputs_manifest["pins"].items()):
        lines.append("- `%s`: `%s`" % (task, rec))
    lines += [
        "",
        "`inputs_manifest.json` records `%d` verified input files (path, "
        "bytes, sha256, role, verification anchor)."
        % inputs_manifest["n_input_files"],
        "",
        "## Outputs",
        "",
    ]
    for key, entry in outputs.items():
        for kind, rec in entry["files"].items():
            lines.append("- %s %s: `%s` (%d bytes, sha256 `%s`)"
                         % (key, kind, rec["path"], rec["bytes"],
                            rec["sha256"]))
    lines += [
        "- `tables.json`, `tables.md`, `figures_manifest.json`, "
        "`inputs_manifest.json`, `token_scan.json` in the output folder.",
        "",
        "## Caveats",
        "",
        "- Aggregate outputs only; no per-patient rows, scores, images, "
        "labels or metadata on the Mac.",
        "- `b3-fold` is SEEN and excluded from the primary estimate; "
        "`dinov2cx11` is supplementary (seen-pipeline).",
        "- Duplicate-analysis cells are single-partition (p0-split-01), so "
        "no protocol CI is defined for them.",
        "- Negatives description is descriptive only; no clinical or "
        "diagnostic claim.",
        "",
    ]
    return "\n".join(lines)


def run_render(inputs_root, out_dir, pins, write_manifest=True):
    data, input_records = load_verified_inputs(inputs_root, pins)
    tables = build_tables(data)
    fig_data = build_figure_data(data)

    titles = {
        "fig1": "Figure 1. Primary Delta_select (mean over 10 pre-specified "
                "partitions) and per-partition split",
        "fig2": "Figure 2. Delta_select across backbones x poolings "
                "(protocol 95% CI, mean over p0-split-01..10)",
        "fig3": "Figure 3. Duplicate analyses: Delta_select across analyses, "
                "backbones, pHash thresholds and poolings",
    }
    figs = {
        "fig1": draw_fig1(fig_data["fig1"]["payload"], titles["fig1"]),
        "fig2": draw_fig2(fig_data["fig2"]["payload"], titles["fig2"]),
        "fig3": draw_fig3(fig_data["fig3"]["payload"], titles["fig3"]),
    }

    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for key in ("fig1", "fig2", "fig3"):
        files = _save_figure(figs[key], FIGURE_STEMS[key], figures_dir,
                             titles[key])
        outputs[key] = {
            "stem": FIGURE_STEMS[key],
            "title": titles[key],
            "files": files,
            "trace": fig_data[key]["trace"],
            "derived": fig_data[key]["derived"],
        }

    generated = utc_now()
    tables["generated_utc"] = generated
    probs = assert_aggregate_only(tables, max_list=1000)
    _require(not probs, "tables.json not aggregate-only: %s" % probs[:3])
    tables_path = out_dir / "tables.json"
    _write_json_atomic(tables_path, tables)
    md_text = render_tables_md(tables)
    md_path = out_dir / "tables.md"
    _write_text_atomic(md_path, md_text)

    inputs_manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "generated_utc": generated,
        "pins": {k: pins[k] for k in PIN_KEYS},
        "n_input_files": len(input_records),
        "all_verified": True,
        "inputs": input_records,
    }
    probs = assert_aggregate_only(inputs_manifest, max_list=1000)
    _require(not probs,
             "inputs_manifest not aggregate-only: %s" % probs[:3])
    im_path = out_dir / "inputs_manifest.json"
    _write_json_atomic(im_path, inputs_manifest)

    manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "generated_utc": generated,
        "pins": {k: pins[k] for k in PIN_KEYS},
        "n_input_files": len(input_records),
        "inputs_manifest": display_path(im_path),
        "inputs_manifest_sha256": sha256_file(im_path),
        "tables_json": {"path": display_path(tables_path),
                        "bytes": int(tables_path.stat().st_size),
                        "sha256": sha256_file(tables_path)},
        "tables_md": {"path": display_path(md_path),
                      "bytes": int(md_path.stat().st_size),
                      "sha256": sha256_file(md_path)},
        "outputs": outputs,
        "figures_dir": display_path(figures_dir),
        "tool_versions": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "checks": {
            "all_inputs_sha256_verified": True,
            "all_plots_read_from_json": True,
            "no_hardcoded_numbers": True,
            "aggregate_only": True,
            "banner_stamp_embedded": True,
            "expected_inputs": {
                "grid_config_results": N_GRID_CONFIGS,
                "grid_config_results_pulled": N_GRID_CONFIGS,
                "protocol_bootstrap": len(BACKBONES) * len(POOLINGS),
                "protocol_bootstrap_pulled": len(BACKBONES) * len(POOLINGS),
                "duplicate_cells": N_DUP_CELLS,
                "anchors": len(PIN_KEYS),
            },
            "grid_configs_in_tables": len(tables["grid"]["configs"]),
            "duplicate_cells_in_tables": len(tables["duplicates"]["cells"]),
            "n_trace_values": {
                k: len(outputs[k]["trace"]) for k in ("fig1", "fig2", "fig3")
            },
        },
    }
    probs = assert_aggregate_only(manifest, max_list=1000)
    _require(not probs, "manifest not aggregate-only: %s" % probs[:3])

    manifest_path = out_dir / "figures_manifest.json"
    if write_manifest:
        _write_json_atomic(manifest_path, manifest)
        notes_path = out_dir / "NOTES.md"
        _write_text_atomic(notes_path,
                           _build_notes(tables, inputs_manifest, fig_data,
                                        outputs))
    return manifest


TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join([
        "hf" + "_" + r"[A-Za-z0-9]{16,}",
        "KG" + "AT_" + r"[A-Za-z0-9_\-]{10,}",
        r"\bsk-[A-Za-z0-9_\-]{16,}",
        "gh" + "p_" + r"[A-Za-z0-9]{16,}",
        r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])",
        r"(?:AKIA|ASIA)[0-9A-Z]{16}",
        r"xox[baprs]-[0-9A-Za-z-]{10,}",
        r"-----BEGIN [A-Z ]+-----",
        r"(?i:Bearer\s+[A-Za-z0-9\-_\.]{16,})",
        r"(?i:(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'][^\"']{8,}"
        r"[\"'])",
    ]) + r")"
)


def token_scan(out_dir):
    out_dir = Path(out_dir)
    project = Path.cwd()
    targets = [
        project / "scripts/paper0/rob/t10_figures.py",
        project / "scripts/paper0/rob/test_t10_figures.py",
        project / "runs/reports/p0-fix1-t10.md",
    ]
    suffixes = (".py", ".json", ".md", ".txt", ".log", ".jsonl")
    skip_names = ("kaggle.token", "hf.token", "wandb.token", "token_scan.json")
    files = [p for p in targets if p.is_file()]
    if out_dir.is_dir():
        for p in sorted(out_dir.rglob("*")):
            if (p.is_file() and p.suffix in suffixes
                    and p.name not in skip_names):
                files.append(p)
    hits = []
    files_scanned = 0
    for p in files:
        if p.name in skip_names:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        for m in TOKEN_RE.finditer(text):
            hits.append({
                "path": display_path(p),
                "match": m.group(0)[:8] + "...",
                "span_len": len(m.group(0)),
            })
    report = {
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "scanned_utc": utc_now(),
        "files_scanned": files_scanned,
        "token_files_opened": False,
        "credential_hits": len(hits),
        "hits": hits,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "token_scan.json"
    _write_json_atomic(dest, report)
    return report


def load_pins(pins_json):
    pins = {
        "t3_finalize_sha256": PINNED_T3_FINALIZE_SHA256,
        "t4_finalize_sha256": PINNED_T4_FINALIZE_SHA256,
        "t5_finalize_sha256": PINNED_T5_FINALIZE_SHA256,
        "t6_finalize_sha256": PINNED_T6_FINALIZE_SHA256,
        "t7_finalize_sha256": PINNED_T7_FINALIZE_SHA256,
        "t8_finalize_sha256": PINNED_T8_FINALIZE_SHA256,
    }
    if pins_json:
        p = Path(pins_json)
        _require(p.is_file(), "missing pins json %s" % p)
        obj = json.loads(p.read_text(encoding="utf-8"))
        _require(isinstance(obj, dict), "pins json not an object")
        for k in PIN_KEYS:
            _require(isinstance(obj.get(k), str) and len(obj[k]) == 64,
                     "pins json missing %s" % k)
            pins[k] = obj[k]
    return pins


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix1 aggregate tables and figures (JSON only)")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix1-t10")
    ap.add_argument("--pins-json", default=None)
    ap.add_argument("--token-scan", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        if args.token_scan:
            rep = token_scan(args.out_dir)
            print("token_scan files_scanned=%d credential_hits=%d"
                  % (rep["files_scanned"], rep["credential_hits"]))
            return 0 if rep["credential_hits"] == 0 else 1
        pins = load_pins(args.pins_json)
        manifest = run_render(args.inputs_root, args.out_dir, pins)
        elapsed = round(time.time() - t0, 3)
        print("tables+figures OK: inputs=%d grid_configs=%d dup_cells=%d "
              "elapsed_s=%.3f manifest=%s"
              % (manifest["n_input_files"],
                 manifest["checks"]["grid_configs_in_tables"],
                 manifest["checks"]["duplicate_cells_in_tables"], elapsed,
                 display_path(Path(args.out_dir) / "figures_manifest.json")))
        return 0
    except FigureError as exc:
        print("FIGURE_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("FIGURE_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
