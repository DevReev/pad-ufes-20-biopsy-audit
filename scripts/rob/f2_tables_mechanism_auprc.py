#!/usr/bin/env python3
"""f2_tables_mechanism_auprc.py -- Paper 0 fix2 mechanism and AUPRC tables (Mac, aggregate JSON only).

Paper 0, frozen protocol v1.0; pre-specified analysis
Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Reads ONLY verified aggregate JSON results from the fix1 grid tickets
(runs/paper0/fix1-t3/t4/t5/t6/out; no per-patient score files, no images,
no metadata, no labels):
  * per-config JSONs <backbone>__p0-split-XX__<pooling>.json for
    4 backbones x 2 poolings x 10 pre-specified partitions p0-split-01..10
    (80 configs) -> mechanism table and AUPRC table, each as the mean
    over the 10 partitions.

Verification chain (fail-closed): each grid ticket's finalize_record.json is
pinned by sha256 (same pins as fix1-t10); its manifest sha256, then every
config JSON's sha256, are checked against the finalize record; banners,
stamps, task, protocol sha256 and coordinate fields are asserted. Every loaded
input's path, bytes and sha256 are recorded in inputs_manifest.json.

Every number in tables.json is tagged with its source file(s) (path, sha256,
JSON path); derived numbers carry their formula and operand source files.
In tables.md each row cites a Source registry key; section 4 lists every
source file path and sha256 behind every registry key.

b3-fold is SEEN and excluded from these tables. dinov2cx11 is a supplementary
backbone (seen-pipeline) and is labelled as such everywhere.

Outputs (under --out-dir):
  tables.md
  tables.json
  inputs_manifest.json
  token_scan.json (with --token-scan)

CLI:
  python3 scripts/paper0/rob/f2_tables_mechanism_auprc.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix2
  python3 scripts/paper0/rob/f2_tables_mechanism_auprc.py --token-scan \
      --out-dir runs/paper0/fix2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# Banner / stamp / protocol identity
# --------------------------------------------------------------------------- #
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix2"
PROTOCOL_SHA256 = (
    "8cbe80aed184fbd8f96a51e520796d45076b5bcbf647dad98075d008c9a9f7aa"
)

PROTOCOL_BACKBONES = ("dinov2ref", "clip", "convnext")
SUPPLEMENTARY_BACKBONE = "dinov2cx11"
BACKBONES = PROTOCOL_BACKBONES + (SUPPLEMENTARY_BACKBONE,)
POOLINGS = ("max", "mean")
P0_PARTITIONS = tuple(f"p0-split-{i:02d}" for i in range(1, 11))
ARMS = ("A", "A_restricted", "B", "C")
NEG_DIAGNOSTICS = ("ACK", "NEV", "SEK")
ALL_DIAGNOSTICS = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")

LABEL_PROTOCOL = "pre-specified"
LABEL_SUPP = "supplementary (seen-pipeline)"
SEEN_LABEL = "SEEN, excluded from these tables"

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
PINNED = {
    "t3_finalize_sha256": "e094543543acfb7b783c6ababc344c5c3888b144531aba55a2a055e1722a5691",
    "t4_finalize_sha256": "0e98a2651e32534ed9842118a8efa220af5c9aa1047c1cee42ab3bf947600337",
    "t5_finalize_sha256": "6a281c599d676b5f103d33dc3cb6f0332249244cb99ec8b6d6c354d45505615d",
    "t6_finalize_sha256": "77ca675cbd2232b3e8e47bd138730b66924b62fc1e3ab7a3c4955e24ba2c4732",
}
N_CONFIGS_PER_BACKBONE = 22
N_PROTOCOL_POOLINGS_PER_BACKBONE = 2

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "unit_ids", "case_id", "image_id", "image_ids", "image_key", "img_key",
    "img_id", "img_ids", "lesion_id", "slide_id", "instance_id",
    "score_rows", "scores_rows", "row_scores", "oof_rows", "patient_clusters",
    "per_patient_scores", "patient_scores", "patient_labels",
}


class TablesError(RuntimeError):
    """Fail-closed error."""


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #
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
        raise TablesError(msg)


def dig(obj, dotted: str):
    if dotted == "":
        return obj
    cur = obj
    for key in dotted.split("."):
        if isinstance(cur, dict):
            if key not in cur:
                raise TablesError("missing JSON path: %s" % dotted)
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                idx = int(key)
            except ValueError:
                raise TablesError("bad list index in path: %s" % dotted)
            if idx < 0 or idx >= len(cur):
                raise TablesError("list index out of range: %s" % dotted)
            cur = cur[idx]
        else:
            raise TablesError("path descends into scalar: %s" % dotted)
    return cur


def _require_number(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    _require(math.isfinite(float(value)), "%s is not finite" % what)
    return float(value)


def _require_int(value, what):
    v = _require_number(value, what)
    _require(float(v).is_integer(), "%s is not an integer" % what)
    return int(v)


def assert_aggregate_only(obj, path="root", max_list=200):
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
            for i, v in enumerate(node[: int(max_list)]):
                walk(v, "%s[%d]" % (where, i), depth + 1)

    walk(obj, path, 0)
    return problems


def _check_aggregate(obj, label, max_list=200):
    probs = assert_aggregate_only(obj, max_list=max_list)
    _require(not probs, "%s is not aggregate-only: %s" % (label, probs[:3]))


def _read_json(path, label):
    p = Path(path)
    _require(p.is_file(), "missing input %s (%s)" % (label, display_path(p)))
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TablesError("unparseable input %s: %s" % (label, exc))
    _require(isinstance(obj, dict), "input %s is not a JSON object" % label)
    _check_aggregate(obj, label)
    return obj


def _banner_ok(obj, task):
    _require(obj.get("banner") in (BANNER, PROTOCOL_BANNER),
             "%s banner mismatch" % task)


# --------------------------------------------------------------------------- #
# Loader with sha256 verification chain
# --------------------------------------------------------------------------- #
def load_verified_inputs(inputs_root, pins=None):
    """Load and verify the 80 p0-split grid config JSONs (4 bb x 2 pool x 10)."""
    root = Path(inputs_root)
    pins = dict(PINNED if pins is None else pins)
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

    data = {"grid": {}, "anchors": {}}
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
                   "pinned sha256 (fix1-t10 pins)", {"task": task})
        data["anchors"][task] = {"path": display_path(fr_path),
                                 "sha256": fr_sha}
        _require(int(fr.get("n_configs_finalized", -1))
                 == N_CONFIGS_PER_BACKBONE,
                 "%s finalize n_configs_finalized mismatch" % task)
        _require(int(fr.get("n_protocol_bootstrap_files", -1))
                 == N_PROTOCOL_POOLINGS_PER_BACKBONE,
                 "%s finalize n_protocol_bootstrap_files mismatch" % task)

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
        for bb_salt in P0_PARTITIONS + ("b3-fold",):
            for pooling in POOLINGS:
                expected_ids.add("%s__%s__%s" % (bb, bb_salt, pooling))
        _require(set(entries) == expected_ids,
                 "%s config set mismatch (expected %d configs)"
                 % (task, len(expected_ids)))

        data["grid"][bb] = {}
        for salt in P0_PARTITIONS:
            data["grid"][bb][salt] = {}
            for pooling in POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                ent = entries[cid]
                _require(ent.get("status") == "OK",
                         "%s status not OK" % cid)
                out_path = task_dir / "out" / ("%s.json" % cid)
                _require(out_path.is_file(),
                         "missing config %s" % display_path(out_path))
                out_sha = sha256_file(out_path)
                _require(out_sha == ent.get("final_json_sha256"),
                         "%s out sha256 != finalize_record final_json_sha256"
                         % cid)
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
                _require(obj.get("protocol_sha256") == PROTOCOL_SHA256,
                         "config %s protocol sha256 mismatch" % cid)
                add_record(out_path, out_sha, "grid_config_result",
                           "finalize_record.final_json_sha256",
                           {"config_id": cid})
                data["grid"][bb][salt][pooling] = {
                    "obj": obj,
                    "path": display_path(out_path),
                    "sha256": out_sha,
                    "config_id": cid,
                }
    return data, input_records


# --------------------------------------------------------------------------- #
# Tag helpers: every number carries its source file(s) + sha256 + JSON path
# --------------------------------------------------------------------------- #
def _sources_of(values_entries, json_path_suffix):
    out = []
    for entry in values_entries:
        out.append({
            "path": entry["path"],
            "sha256": entry["sha256"],
            "json_path": json_path_suffix,
        })
    return out


def _mean_tag(values, entries, json_path_suffix):
    _require(len(values) == len(entries) == len(P0_PARTITIONS),
             "mean tag length mismatch")
    vals = [_require_number(v, json_path_suffix) for v in values]
    return {
        "value": float(math.fsum(vals) / len(vals)),
        "aggregation": "mean over p0-split-01..10",
        "n": len(vals),
        "sources": _sources_of(entries, json_path_suffix),
    }


def _minmax_tag(values, entries, json_path_suffix):
    _require(len(values) == len(entries) == len(P0_PARTITIONS),
             "minmax tag length mismatch")
    vals = [_require_number(v, json_path_suffix) for v in values]
    return {
        "min": {"value": float(min(vals)),
                "aggregation": "min over p0-split-01..10",
                "n": len(vals),
                "sources": _sources_of(entries, json_path_suffix)},
        "max": {"value": float(max(vals)),
                "aggregation": "max over p0-split-01..10",
                "n": len(vals),
                "sources": _sources_of(entries, json_path_suffix)},
    }


def _const_tag(values, entries, json_path_suffix, what, is_int=False):
    _require(len(values) == len(entries) == len(P0_PARTITIONS),
             "const tag length mismatch")
    if is_int:
        vals = [_require_int(v, what) for v in values]
    else:
        vals = [_require_number(v, what) for v in values]
    _require(all(v == vals[0] for v in vals),
             "%s not constant across p0-split-01..10" % what)
    return {
        "value": int(vals[0]) if is_int else float(vals[0]),
        "constant_across_partitions": True,
        "n": len(vals),
        "sources": _sources_of(entries, json_path_suffix),
    }


def _source_pairs(tag):
    """Unique (path, sha256) pairs referenced by a tag."""
    seen = {}
    for s in tag.get("sources", []):
        seen[(s["path"], s["sha256"])] = None
    return [{"path": p, "sha256": h} for (p, h) in sorted(seen)]


def _derived(value, formula, operands):
    srcs = {}
    for t in operands:
        for s in _source_pairs(t):
            srcs[(s["path"], s["sha256"])] = None
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "derived value not numeric")
    return {
        "value": float(value),
        "formula": formula,
        "sources": [{"path": p, "sha256": h} for (p, h) in sorted(srcs)],
    }


def _derived_bool(value, formula, operands):
    return {
        "value": bool(value),
        "formula": formula,
        "sources": _derived(0.0, formula, operands)["sources"],
    }


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def _labels_for(bb):
    return [LABEL_PROTOCOL] if bb in PROTOCOL_BACKBONES else [LABEL_SUPP]


def _entries_for(data, bb, pooling):
    return [data["grid"][bb][salt][pooling] for salt in P0_PARTITIONS]


def _objs_for(data, bb, pooling):
    return [e["obj"] for e in _entries_for(data, bb, pooling)]


def build_mechanism_rows(data):
    rows = []
    for bb in BACKBONES:
        for pooling in POOLINGS:
            entries = _entries_for(data, bb, pooling)
            cfgs = _objs_for(data, bb, pooling)
            mechs = [c["mechanism"] for c in cfgs]

            auc_removed = [m["auc_pos_vs_removed_neg"] for m in mechs]
            auc_retained = [m["auc_pos_vs_retained_neg"] for m in mechs]
            auc_diff_per_split = [float(a) - float(b)
                                  for a, b in zip(auc_removed, auc_retained)]
            identity_estimates = [m["identity_estimate"] for m in mechs]
            delta_estimates = [m["delta_select_estimate"] for m in mechs]
            primary_points = [c["primary_delta_select"]["point"] for c in cfgs]
            residuals = [m["identity_residual"] for m in mechs]
            fracs = [m["fraction_removed"] for m in mechs]

            # sanity checks (fail closed)
            for m, c in zip(mechs, cfgs):
                _require(m.get("identity_applicable") is True,
                         "%s identity_applicable not true" % bb)
                tol_id = _require_number(m.get("identity_tolerance"),
                                         "identity_tolerance")
                _require(abs(float(m["identity_residual"])) <= tol_id,
                         "%s identity residual exceeds tolerance" % bb)
                recomputed = float(m["fraction_removed"]) * (
                    float(m["auc_pos_vs_removed_neg"])
                    - float(m["auc_pos_vs_retained_neg"]))
                _require(abs(recomputed - float(m["identity_estimate"])) <= 1e-12,
                         "%s identity_estimate != fraction*(difference)" % bb)
                _require(abs(float(m["delta_select_estimate"])
                             - float(c["primary_delta_select"]["point"])) <= 1e-12,
                         "%s delta_select_estimate != primary point" % bb)
                _require(abs(float(m["fraction_removed"]) - 590.0 / 730.0) <= 1e-15,
                         "%s fraction_removed != 590/730" % bb)

            n_pos = _const_tag([m["n_positives"] for m in mechs], entries,
                               "mechanism.n_positives", "n_positives", True)
            n_rem = _const_tag([m["n_removed_negatives"] for m in mechs], entries,
                               "mechanism.n_removed_negatives",
                               "n_removed_negatives", True)
            n_ret = _const_tag([m["n_retained_negatives"] for m in mechs], entries,
                               "mechanism.n_retained_negatives",
                               "n_retained_negatives", True)
            n_tot = _const_tag([m["n_total_negatives"] for m in mechs], entries,
                               "mechanism.n_total_negatives",
                               "n_total_negatives", True)
            _require(n_rem["value"] == 590 and n_ret["value"] == 140
                     and n_tot["value"] == 730 and n_pos["value"] == 643,
                     "%s mechanism counts mismatch (expected 643/590/140/730)"
                     % bb)

            frac_tag = _const_tag(fracs, entries, "mechanism.fraction_removed",
                                  "fraction_removed")
            _require(abs(frac_tag["value"] - 590.0 / 730.0) <= 1e-15,
                     "%s fraction_removed != 590/730" % bb)

            rem_mean = _mean_tag(auc_removed, entries,
                                 "mechanism.auc_pos_vs_removed_neg")
            ret_mean = _mean_tag(auc_retained, entries,
                                 "mechanism.auc_pos_vs_retained_neg")
            rem_mm = _minmax_tag(auc_removed, entries,
                                 "mechanism.auc_pos_vs_removed_neg")
            ret_mm = _minmax_tag(auc_retained, entries,
                                 "mechanism.auc_pos_vs_retained_neg")
            diff_mean_tag = _mean_tag(auc_diff_per_split, entries,
                                      "mechanism.auc_pos_vs_removed_neg - "
                                      "mechanism.auc_pos_vs_retained_neg")
            diff_of_means = _derived(
                float(rem_mean["value"]) - float(ret_mean["value"]),
                "mean_auc_pos_vs_removed - mean_auc_pos_vs_retained",
                [rem_mean, ret_mean])
            identity_product = _derived(
                float(frac_tag["value"]) * float(diff_of_means["value"]),
                "(590/730) * (mean_auc_pos_vs_removed - mean_auc_pos_vs_retained)",
                [frac_tag, rem_mean, ret_mean])
            identity_est_mean = _mean_tag(identity_estimates, entries,
                                          "mechanism.identity_estimate")
            delta_mean = _mean_tag(delta_estimates, entries,
                                   "mechanism.delta_select_estimate")
            primary_point_mean = _mean_tag(primary_points, entries,
                                           "primary_delta_select.point")
            id_minus_delta = _derived(
                float(identity_product["value"]) - float(delta_mean["value"]),
                "identity_product - mean_delta_select",
                [identity_product, delta_mean])
            id_minus_delta_abs = _derived(
                abs(float(id_minus_delta["value"])),
                "|identity_product - mean_delta_select|",
                [identity_product, delta_mean])
            res_mean_abs = _derived(
                float(math.fsum(abs(float(r)) for r in residuals) / len(residuals)),
                "mean(|identity_residual|) over p0-split-01..10",
                [frac_tag, rem_mean, ret_mean, delta_mean])
            res_max_abs = _derived(
                float(max(abs(float(r)) for r in residuals)),
                "max(|identity_residual|) over p0-split-01..10",
                [frac_tag, rem_mean, ret_mean, delta_mean])
            identity_pass = _derived_bool(
                abs(float(id_minus_delta["value"])) <= 1e-9,
                "|identity_product - mean_delta_select| <= 1e-9",
                [identity_product, delta_mean])

            rows.append({
                "backbone": bb,
                "pooling": pooling,
                "labels": _labels_for(bb),
                "registry_key": f"reg:{bb}__{pooling}",
                "n_positives": n_pos,
                "n_removed_negatives": n_rem,
                "n_retained_negatives": n_ret,
                "n_total_negatives": n_tot,
                "fraction_removed_590_of_730": frac_tag,
                "auc_pos_vs_removed_neg_mean": rem_mean,
                "auc_pos_vs_removed_neg_min": rem_mm["min"],
                "auc_pos_vs_removed_neg_max": rem_mm["max"],
                "auc_pos_vs_retained_neg_mean": ret_mean,
                "auc_pos_vs_retained_neg_min": ret_mm["min"],
                "auc_pos_vs_retained_neg_max": ret_mm["max"],
                "auc_difference_mean_per_split": diff_mean_tag,
                "auc_difference_of_means": diff_of_means,
                "identity_product_590_730_times_difference": identity_product,
                "identity_estimate_mean_per_split": identity_est_mean,
                "delta_select_mean": delta_mean,
                "primary_delta_select_point_mean": primary_point_mean,
                "identity_product_minus_delta_select": id_minus_delta,
                "identity_product_minus_delta_select_abs": id_minus_delta_abs,
                "identity_residual_mean_abs": res_mean_abs,
                "identity_residual_max_abs": res_max_abs,
                "identity_check_pass_1e_9": identity_pass,
            })
    return rows


def build_diagnosis_rows(data):
    rows = []
    for bb in BACKBONES:
        for pooling in POOLINGS:
            entries = _entries_for(data, bb, pooling)
            cfgs = _objs_for(data, bb, pooling)
            mechs = [c["mechanism"] for c in cfgs]
            by_diag = [m["by_negative_diagnosis"] for m in mechs]
            for diag in NEG_DIAGNOSTICS:
                _require(all(diag in bd for bd in by_diag),
                         "%s %s missing diagnosis %s" % (bb, pooling, diag))
                n_rem = _const_tag([bd[diag]["n_removed"] for bd in by_diag],
                                   entries,
                                   f"mechanism.by_negative_diagnosis.{diag}.n_removed",
                                   f"{diag}.n_removed", True)
                n_ret = _const_tag([bd[diag]["n_retained"] for bd in by_diag],
                                   entries,
                                   f"mechanism.by_negative_diagnosis.{diag}.n_retained",
                                   f"{diag}.n_retained", True)
                auc_rem = [bd[diag]["auc_pos_vs_removed"] for bd in by_diag]
                auc_ret = [bd[diag]["auc_pos_vs_retained"] for bd in by_diag]
                m_rem = [bd[diag]["mean_score_removed"] for bd in by_diag]
                m_ret = [bd[diag]["mean_score_retained"] for bd in by_diag]
                auc_contrast_split = [float(a) - float(b)
                                      for a, b in zip(auc_rem, auc_ret)]
                score_contrast_split = [float(a) - float(b)
                                        for a, b in zip(m_rem, m_ret)]
                auc_rem_mean = _mean_tag(
                    auc_rem, entries,
                    f"mechanism.by_negative_diagnosis.{diag}.auc_pos_vs_removed")
                auc_ret_mean = _mean_tag(
                    auc_ret, entries,
                    f"mechanism.by_negative_diagnosis.{diag}.auc_pos_vs_retained")
                m_rem_mean = _mean_tag(
                    m_rem, entries,
                    f"mechanism.by_negative_diagnosis.{diag}.mean_score_removed")
                m_ret_mean = _mean_tag(
                    m_ret, entries,
                    f"mechanism.by_negative_diagnosis.{diag}.mean_score_retained")
                auc_contrast_mean = _mean_tag(
                    auc_contrast_split, entries,
                    f"mechanism.by_negative_diagnosis.{diag}."
                    "auc_pos_vs_removed - auc_pos_vs_retained")
                auc_contrast_of_means = _derived(
                    float(auc_rem_mean["value"]) - float(auc_ret_mean["value"]),
                    "mean_auc_pos_vs_removed - mean_auc_pos_vs_retained",
                    [auc_rem_mean, auc_ret_mean])
                score_contrast_mean = _mean_tag(
                    score_contrast_split, entries,
                    f"mechanism.by_negative_diagnosis.{diag}."
                    "mean_score_removed - mean_score_retained")
                score_contrast_of_means = _derived(
                    float(m_rem_mean["value"]) - float(m_ret_mean["value"]),
                    "mean_score_removed - mean_score_retained",
                    [m_rem_mean, m_ret_mean])
                rows.append({
                    "backbone": bb,
                    "pooling": pooling,
                    "labels": _labels_for(bb),
                    "diagnosis": diag,
                    "registry_key": f"reg:{bb}__{pooling}",
                    "n_removed": n_rem,
                    "n_retained": n_ret,
                    "auc_pos_vs_removed_mean": auc_rem_mean,
                    "auc_pos_vs_retained_mean": auc_ret_mean,
                    "auc_contrast_mean_per_split": auc_contrast_mean,
                    "auc_contrast_of_means": auc_contrast_of_means,
                    "mean_score_removed_mean": m_rem_mean,
                    "mean_score_retained_mean": m_ret_mean,
                    "score_contrast_mean_per_split": score_contrast_mean,
                    "score_contrast_of_means": score_contrast_of_means,
                })
    return rows


def build_auprc_rows(data):
    rows = []
    for bb in BACKBONES:
        for pooling in POOLINGS:
            entries = _entries_for(data, bb, pooling)
            cfgs = _objs_for(data, bb, pooling)
            for arm in ARMS:
                arms = [c["arms"][arm] for c in cfgs]
                auprc = [a["auprc"] for a in arms]
                baseline = [a["auprc_prevalence_baseline"] for a in arms]
                prevalence = [a["prevalence"] for a in arms]
                for a, b in zip(baseline, prevalence):
                    _require(abs(float(a) - float(b)) <= 1e-15,
                             "%s %s %s baseline != prevalence" % (bb, pooling, arm))
                n_pat = _const_tag([a["n_patients"] for a in arms], entries,
                                   f"arms.{arm}.n_patients", "n_patients", True)
                n_pos_pat = _const_tag([a["n_positive_patients"] for a in arms],
                                       entries, f"arms.{arm}.n_positive_patients",
                                       "n_positive_patients", True)
                n_neg_pat = _const_tag([a["n_negative_patients"] for a in arms],
                                       entries, f"arms.{arm}.n_negative_patients",
                                       "n_negative_patients", True)
                _require(n_pat["value"] == n_pos_pat["value"] + n_neg_pat["value"],
                         "%s pos+neg != n_patients" % arm)
                auprc_mean = _mean_tag(auprc, entries, f"arms.{arm}.auprc")
                auprc_mm = _minmax_tag(auprc, entries, f"arms.{arm}.auprc")
                baseline_tag = _const_tag(
                    baseline, entries, f"arms.{arm}.auprc_prevalence_baseline",
                    "auprc_prevalence_baseline")
                baseline_tag["reported_prevalence"] = _const_tag(
                    prevalence, entries, f"arms.{arm}.prevalence", "prevalence")
                _require(abs(float(baseline_tag["value"])
                             - float(baseline_tag["reported_prevalence"]["value"]))
                         <= 1e-15,
                         "%s %s %s baseline != prevalence" % (bb, pooling, arm))
                minus_baseline = _derived(
                    float(auprc_mean["value"]) - float(baseline_tag["value"]),
                    "mean_auprc - prevalence_baseline",
                    [auprc_mean, baseline_tag])
                rows.append({
                    "backbone": bb,
                    "pooling": pooling,
                    "labels": _labels_for(bb),
                    "arm": arm,
                    "registry_key": f"reg:{bb}__{pooling}",
                    "n_patients": n_pat,
                    "n_positive_patients": n_pos_pat,
                    "n_negative_patients": n_neg_pat,
                    "auprc_mean": auprc_mean,
                    "auprc_min": auprc_mm["min"],
                    "auprc_max": auprc_mm["max"],
                    "auprc_prevalence_baseline": baseline_tag,
                    "auprc_minus_baseline": minus_baseline,
                })
    return rows


def build_registry(data):
    reg = {}
    for bb in BACKBONES:
        for pooling in POOLINGS:
            key = f"reg:{bb}__{pooling}"
            entries = _entries_for(data, bb, pooling)
            reg[key] = {
                "backbone": bb,
                "pooling": pooling,
                "labels": _labels_for(bb),
                "n_files": len(entries),
                "partition_salts": list(P0_PARTITIONS),
                "files": [{"config_id": e["config_id"],
                           "path": e["path"],
                           "sha256": e["sha256"],
                           "bytes": int(Path(e["path"]).stat().st_size)}
                          for e in entries],
            }
    return reg


def build_tables(data):
    return {
        "task": TASK_ID,
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_sha256": PROTOCOL_SHA256,
        "definition": {
            "unit_of_aggregation": "mean over the 10 pre-specified partitions p0-split-01..10",
            "b3_fold": SEEN_LABEL,
            "dinov2cx11": LABEL_SUPP,
            "separation": (
                "AUC(positives vs removed negatives) > AUC(positives vs retained "
                "negatives) separates the two negative groups; the identity "
                "Delta_select = (590/730) * (AUC(positives vs removed negatives) - "
                "AUC(positives vs retained negatives)) is checked against Delta_select."
            ),
            "auprc": "AUPRC = average_precision_score on pooled OOF patient scores; prevalence baseline = positive-patient prevalence of the arm.",
            "mechanism_source_fields": [
                "mechanism.auc_pos_vs_removed_neg",
                "mechanism.auc_pos_vs_retained_neg",
                "mechanism.by_negative_diagnosis.ACK/NEV/SEK",
                "mechanism.fraction_removed",
                "mechanism.identity_estimate",
                "mechanism.identity_residual",
                "mechanism.delta_select_estimate",
            ],
            "auprc_source_fields": ["arms.<arm>.auprc",
                                    "arms.<arm>.auprc_prevalence_baseline",
                                    "arms.<arm>.prevalence"],
        },
        "source_registry": build_registry(data),
        "mechanism": {
            "table_id": "mechanism",
            "rows": build_mechanism_rows(data),
        },
        "mechanism_by_negative_diagnosis": {
            "table_id": "mechanism_by_negative_diagnosis",
            "rows": build_diagnosis_rows(data),
        },
        "auprc": {
            "table_id": "auprc",
            "rows": build_auprc_rows(data),
        },
        "excluded": {
            "b3-fold": SEEN_LABEL,
            "note": "b3-fold configs are in the fix1 grid but SEEN and are not used here; dinov2cx11 is labelled supplementary (seen-pipeline).",
        },
    }


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def _fmt(v, sig=10):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == 0.0:
            return "0"
        if abs(v) < 1e-4 or abs(v) >= 1e6:
            return f"{v:.{sig - 1}e}"
        return f"{v:.{sig}g}"
    return str(v)


def _tv(node, key):
    return node[key]["value"]


def _md_esc(s):
    return str(s).replace("|", "\\|")


def render_tables_md(tables, generated_utc):
    lines = []
    lines.append(f"# Paper 0 -- fix2 mechanism and AUPRC tables ({TASK_ID})")
    lines.append("")
    lines.append(f"_{PROTOCOL_BANNER}_")
    lines.append("")
    lines.append(f"_Banner: {BANNER}_")
    lines.append("")
    lines.append(f"_Stamp: {STAMP}_")
    lines.append("")
    lines.append(f"Task: `{TASK_ID}` | generated_utc: `{generated_utc}` | "
                 f"protocol sha256: `{PROTOCOL_SHA256}`")
    lines.append("")
    lines.append(
        "Every number below is read from verified fix1 aggregate grid config "
        "JSONs (4 backbones x 2 poolings x 10 pre-specified partitions "
        "`p0-split-01..10`); each cell is the mean over the 10 partitions unless "
        "marked otherwise. Each row's Source column is a registry key; section 4 "
        "lists, for every registry key, the 10 source config files with their full "
        "path and sha256. `tables.json` tags every single number with its exact "
        "source file path, sha256 and JSON path (and derived numbers with their "
        "formula and operand source files). `b3-fold` is SEEN and excluded from "
        "these tables; `dinov2cx11` is labelled \"supplementary (seen-pipeline)\" "
        "everywhere.")
    lines.append("")

    # ---- 1. Mechanism table ------------------------------------------------
    lines.append("## 1. Mechanism table (mean over p0-split-01..10, per backbone x pooling)")
    lines.append("")
    lines.append(
        "Definition: Delta_select = AUROC(A, all 1,373 patients) - "
        "AUROC(A_restricted, 783 patients) = (590/730) * "
        "(AUROC(positives vs removed negatives) - "
        "AUROC(positives vs retained negatives)). The identity check compares "
        "(590/730)*(difference) with Delta_select; both are reported, with their "
        "signed and absolute difference. Per-split identity residual = "
        "Delta_select - (590/730)*(AUROC_removed - AUROC_retained) as recorded in "
        "each config JSON.")
    lines.append("")
    lines.append(
        "| backbone | pooling | labels | n_pos | n_removed_neg | n_retained_neg | "
        "590/730 | AUC pos vs removed (mean) | min | max | "
        "AUC pos vs retained (mean) | min | max | "
        "difference (of means) | identity (590/730)x(difference) | "
        "Delta_select (mean) | identity - Delta_select | |identity - Delta_select| | "
        "mean |residual| | max |residual| | identity PASS | Source |")
    lines.append(
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in tables["mechanism"]["rows"]:
        lines.append(
            "| %s | %s | %s | %d | %d | %d | %.12g | %.10g | %.10g | %.10g | "
            "%.10g | %.10g | %.10g | %.10g | %.10g | %.10g | %.10g | %.10g | "
            "%.3e | %.3e | %s | `%s` |"
            % (
                r["backbone"], r["pooling"], ", ".join(r["labels"]),
                r["n_positives"]["value"],
                r["n_removed_negatives"]["value"],
                r["n_retained_negatives"]["value"],
                r["fraction_removed_590_of_730"]["value"],
                r["auc_pos_vs_removed_neg_mean"]["value"],
                r["auc_pos_vs_removed_neg_min"]["value"],
                r["auc_pos_vs_removed_neg_max"]["value"],
                r["auc_pos_vs_retained_neg_mean"]["value"],
                r["auc_pos_vs_retained_neg_min"]["value"],
                r["auc_pos_vs_retained_neg_max"]["value"],
                r["auc_difference_of_means"]["value"],
                r["identity_product_590_730_times_difference"]["value"],
                r["delta_select_mean"]["value"],
                r["identity_product_minus_delta_select"]["value"],
                r["identity_product_minus_delta_select_abs"]["value"],
                r["identity_residual_mean_abs"]["value"],
                r["identity_residual_max_abs"]["value"],
                "PASS" if r["identity_check_pass_1e_9"]["value"] else "FAIL",
                r["registry_key"],
            ))
    lines.append("")

    # ---- 2. Removed-vs-retained contrast by negative diagnosis -------------
    lines.append("## 2. Removed-vs-retained contrast by negative diagnosis "
                 "(ACK / NEV / SEK; mean over p0-split-01..10)")
    lines.append("")
    lines.append(
        "Negative patient diagnosis = most frequent benign diagnostic among that "
        "patient's images (ties: lexicographically smallest). `contrast` = "
        "removed minus retained (positive contrast means removed negatives score "
        "higher than retained negatives).")
    lines.append("")
    lines.append(
        "| backbone | pooling | diagnosis | labels | n_removed | n_retained | "
        "mean AUC pos vs removed | mean AUC pos vs retained | "
        "AUC contrast (removed - retained) | mean score removed | "
        "mean score retained | score contrast (removed - retained) | Source |")
    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in tables["mechanism_by_negative_diagnosis"]["rows"]:
        lines.append(
            "| %s | %s | %s | %s | %d | %d | %.10g | %.10g | %.10g | %.10g | "
            "%.10g | %.10g | `%s` |"
            % (
                r["backbone"], r["pooling"], r["diagnosis"],
                ", ".join(r["labels"]),
                r["n_removed"]["value"], r["n_retained"]["value"],
                r["auc_pos_vs_removed_mean"]["value"],
                r["auc_pos_vs_retained_mean"]["value"],
                r["auc_contrast_of_means"]["value"],
                r["mean_score_removed_mean"]["value"],
                r["mean_score_retained_mean"]["value"],
                r["score_contrast_of_means"]["value"],
                r["registry_key"],
            ))
    lines.append("")

    # ---- 3. AUPRC table -----------------------------------------------------
    lines.append("## 3. AUPRC table per arm, with prevalence baseline "
                 "(mean over p0-split-01..10)")
    lines.append("")
    lines.append(
        "AUPRC = average_precision_score on pooled out-of-fold patient scores; "
        "prevalence baseline = positive-patient prevalence of the arm. "
        "`AUPRC - baseline` is the mean AUPRC minus the prevalence baseline.")
    lines.append("")
    lines.append(
        "| backbone | pooling | labels | arm | n_patients | n_positive | "
        "n_negative | AUPRC mean | min | max | prevalence baseline | "
        "AUPRC - baseline | Source |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in tables["auprc"]["rows"]:
        lines.append(
            "| %s | %s | %s | %s | %d | %d | %d | %.10g | %.10g | %.10g | "
            "%.10g | %.10g | `%s` |"
            % (
                r["backbone"], r["pooling"], ", ".join(r["labels"]), r["arm"],
                r["n_patients"]["value"], r["n_positive_patients"]["value"],
                r["n_negative_patients"]["value"],
                r["auprc_mean"]["value"], r["auprc_min"]["value"],
                r["auprc_max"]["value"],
                r["auprc_prevalence_baseline"]["value"],
                r["auprc_minus_baseline"]["value"],
                r["registry_key"],
            ))
    lines.append("")

    # ---- 4. Source registry --------------------------------------------------
    lines.append("## 4. Source registry (10 source config files per key: path + sha256)")
    lines.append("")
    for key, reg in tables["source_registry"].items():
        lines.append(f"### `{key}` -- backbone `{reg['backbone']}`, pooling "
                     f"`{reg['pooling']}`, labels: {', '.join(reg['labels'])}")
        lines.append("")
        lines.append("| config_id | path | sha256 | bytes |")
        lines.append("|---|---|---|---:|")
        for f in reg["files"]:
            lines.append(f"| {f['config_id']} | `{f['path']}` | "
                         f"`{f['sha256']}` | {f['bytes']} |")
        lines.append("")

    lines.append("## 5. Provenance and exclusions")
    lines.append("")
    lines.append("- Inputs: verified fix1 grid config JSONs from "
                 "`runs/paper0/fix1-t3/t4/t5/t6/out`; each ticket's "
                 "`finalize_record.json` sha256 is pinned to the value used by "
                 "`fix1-t10` and every config JSON sha256 is checked against it.")
    lines.append("- `b3-fold`: SEEN, excluded from these tables.")
    lines.append("- `dinov2cx11`: supplementary backbone (seen-pipeline), "
                 "labelled as such on every row.")
    lines.append(f"- Banner: {BANNER}")
    lines.append(f"- Stamp: {STAMP}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; token files never opened)
# --------------------------------------------------------------------------- #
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
    ]) + r")"
)


def token_scan(paths, out_dir=None):
    skip_names = ("kaggle.token", "hf.token", "wandb.token", "token_scan.json")
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file() and q.name not in skip_names:
                    files.append(q)
        elif p.is_file() and p.name not in skip_names:
            files.append(p)
    hits = []
    files_scanned = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        for m in TOKEN_RE.finditer(text):
            hits.append({"path": display_path(f),
                         "match": m.group(0)[:8] + "...",
                         "span_len": len(m.group(0))})
    report = {
        "task": TASK_ID,
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "scanned_utc": utc_now(),
        "files_scanned": files_scanned,
        "token_files_opened": False,
        "credential_hits": len(hits),
        "hits": hits,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "token_scan.json").write_text(
            json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run_render(inputs_root, out_dir, pins=None):
    data, input_records = load_verified_inputs(inputs_root, pins=pins)
    tables = build_tables(data)
    generated = utc_now()
    tables["generated_utc"] = generated

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probs = assert_aggregate_only(tables, max_list=200)
    _require(not probs, "tables.json not aggregate-only: %s" % probs[:3])

    tables_json_path = out_dir / "tables.json"
    tables_json_path.write_text(
        json.dumps(tables, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    md_text = render_tables_md(tables, generated)
    tables_md_path = out_dir / "tables.md"
    tables_md_path.write_text(md_text, encoding="utf-8")

    inputs_manifest = {
        "task": TASK_ID,
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_sha256": PROTOCOL_SHA256,
        "generated_utc": generated,
        "pins": dict(PINNED if pins is None else pins),
        "anchors": data["anchors"],
        "n_input_files": len(input_records),
        "all_verified": True,
        "inputs": input_records,
    }
    probs = assert_aggregate_only(inputs_manifest, max_list=200)
    _require(not probs, "inputs_manifest not aggregate-only: %s" % probs[:3])
    im_path = out_dir / "inputs_manifest.json"
    im_path.write_text(
        json.dumps(inputs_manifest, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")

    return {
        "tasks": TASK_ID,
        "tables_json": {"path": display_path(tables_json_path),
                        "bytes": tables_json_path.stat().st_size,
                        "sha256": sha256_file(tables_json_path)},
        "tables_md": {"path": display_path(tables_md_path),
                      "bytes": tables_md_path.stat().st_size,
                      "sha256": sha256_file(tables_md_path)},
        "inputs_manifest": {"path": display_path(im_path),
                            "bytes": im_path.stat().st_size,
                            "sha256": sha256_file(im_path)},
        "n_input_files": len(input_records),
        "n_mechanism_rows": len(tables["mechanism"]["rows"]),
        "n_diagnosis_rows": len(tables["mechanism_by_negative_diagnosis"]["rows"]),
        "n_auprc_rows": len(tables["auprc"]["rows"]),
        "tool_versions": {"python": platform.python_version(),
                          "platform": platform.platform()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix2 mechanism + AUPRC tables (aggregate JSON only)")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix2")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--paths", nargs="*", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        if args.token_scan:
            paths = args.paths if args.paths else [
                "scripts/paper0/rob/f2_tables_mechanism_auprc.py",
                "scripts/paper0/rob/test_f2_tables_mechanism_auprc.py",
                "runs/paper0/fix2",
            ]
            rep = token_scan(paths, out_dir=args.out_dir)
            print("token_scan files_scanned=%d credential_hits=%d"
                  % (rep["files_scanned"], rep["credential_hits"]))
            return 0 if rep["credential_hits"] == 0 else 1
        res = run_render(args.inputs_root, args.out_dir)
        print("tables OK: inputs=%d mechanism_rows=%d diagnosis_rows=%d "
              "auprc_rows=%d elapsed_s=%.3f"
              % (res["n_input_files"], res["n_mechanism_rows"],
                 res["n_diagnosis_rows"], res["n_auprc_rows"],
                 round(time.time() - t0, 3)))
        print(json.dumps({"tables_json": res["tables_json"],
                          "tables_md": res["tables_md"],
                          "inputs_manifest": res["inputs_manifest"]},
                         sort_keys=True))
        return 0
    except TablesError as exc:
        print("TABLES_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("TABLES_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
