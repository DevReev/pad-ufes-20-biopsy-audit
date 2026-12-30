#!/usr/bin/env python3
"""build_supplement.py -- Paper 0 p0-fix6c compiled supplement (Tables S1-S10).

Reads aggregate JSON / markdown sources only; no labels, features, images or
per-patient rows. Writes:
  runs/paper0/p0-fix6c/supplement.md
  runs/paper0/p0-fix6c/supplement_sources.json
Every table cell has a ledger entry (source file, JSON key or path, sha256)
so test_p0_fix6c.py can recompute it from the source file.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import sources_util as U
from sources_util import (
    S, Doc, c_int, c_num, c_gap, c_agg, c_formula, c_text, c_summary,
    c_src_text, c_lit, c_interval, c_combine, c_sci, c_pct, _spec_value,
    fmt_float, jget,
)

OUT = U.OUT_DIR

BB_ORDER = ["dinov2ref", "clip", "convnext", "dinov2cx11"]
BB_PROTOCOL = ["dinov2ref", "clip", "convnext"]
POOLINGS = ["max", "mean"]
TASK = {"dinov2ref": "fix1-t3", "clip": "fix1-t4", "convnext": "fix1-t5",
        "dinov2cx11": "fix1-t6"}
BB_NAME = {
    "dinov2ref": "DINOv2-B/14 reference",
    "clip": "CLIP ViT-B/16",
    "convnext": "ConvNeXt-Base",
    "dinov2cx11": "DINOv2-B/14 earlier pipeline",
}
BB_NAME_T = dict(BB_NAME)
BB_NAME_T["dinov2cx11"] = "DINOv2-B/14 earlier pipeline (supplementary)"


def bb_label(bb):
    return BB_NAME_T[bb]


def part_label(salt):
    if salt == "b3-fold":
        return "Exploratory partition"
    return f"Split {int(salt.split('-')[-1])}"


def pool_label(pl):
    return "Max" if pl == "max" else "Mean"


SPLITS = [f"p0-split-{i:02d}" for i in range(1, 11)]


# --------------------------------------------------------------------------- #
# S1 full grid (88 configurations)
# --------------------------------------------------------------------------- #
def table_s1(doc: Doc):
    configs = []
    for bb in BB_ORDER:
        for pl in POOLINGS:
            for salt in SPLITS + ["b3-fold"]:
                path = f"runs/paper0/{TASK[bb]}/out/{bb}__{salt}__{pl}.json"
                src = S(path)
                src.json()
                cid = f"{bb}__{salt}__{pl}"
                configs.append((bb, pl, salt, src, cid))
    assert len(configs) == 88

    # S1.1
    hdr = ["Feature set", "Pooling", "Partition", "Status",
           "AUROC A", "AUROC A-restricted", "AUROC B", "AUROC C",
           "Δ<sub>select</sub>", "Δ<sub>images</sub>", "Δ<sub>train</sub>", "Identity residual"]
    rows, labels = [], []
    for bb, pl, salt, src, cid in configs:
        if bb == "dinov2cx11":
            st = ("Supplementary earlier pipeline" if salt != "b3-fold"
                  else "Supplementary earlier pipeline; exploratory (seen before protocol)")
        elif salt == "b3-fold":
            st = "Previously used partition (seen before protocol)"
        else:
            st = "Primary grid"
        rows.append([
            c_lit(bb_label(bb)), c_lit(pool_label(pl)),
            c_lit(part_label(salt)), c_lit(st),
            c_num(src, "arms.A.auroc", 3, cid),
            c_num(src, "arms.A_restricted.auroc", 3, cid),
            c_num(src, "arms.B.auroc", 3, cid),
            c_num(src, "arms.C.auroc", 3, cid),
            c_gap(src, "primary_delta_select.point", cid),
            c_gap(src, "secondary_deltas.delta_images.point", cid),
            c_gap(src, "secondary_deltas.delta_train.point", cid),
            c_sci(src, "mechanism.identity_residual", cid),
        ])
        labels.append(cid)
    doc.table(
        "S1.1",
        "Full grid: arm AUROCs, gaps and mechanism identity residual",
        hdr, rows, row_labels=labels,
        note=("All 88 configurations (4 feature sets x 2 poolings x 11 "
              "partitions), one row per configuration. AUROCs to three "
              "decimal places; gaps to four. The previously used partition "
              "was seen before the protocol and is excluded from primary "
              "estimates; reference-pipeline values there were obtained "
              "later. Earlier-pipeline rows are supplementary. That pipeline "
              "had been used before the protocol on the previously used "
              "partition; its results on the ten new partitions were obtained "
              "after the protocol was locked. Identity residual = mechanism identity estimate "
              "minus Δ<sub>select</sub>, shown in scientific notation."))

    # S1.2
    hdr2 = ["Feature set", "Pooling", "Partition",
            "Sens. A", "Spec. A", "Sens. A-restricted", "Spec. A-restricted",
            "Sens. B", "Spec. B", "Sens. C", "Spec. C"]
    rows2, labels2 = [], []
    for bb, pl, salt, src, cid in configs:
        cells = [c_lit(bb_label(bb)), c_lit(pool_label(pl)),
                 c_lit(part_label(salt))]
        for arm in ("A", "A_restricted", "B", "C"):
            cells.append(c_num(
                src, f"arms.{arm}.sensitivity_at_spec_0_90.sensitivity", 3, cid))
            cells.append(c_num(
                src, f"arms.{arm}.sensitivity_at_spec_0_90.achieved_specificity",
                3, cid))
        rows2.append(cells)
        labels2.append(cid)
    doc.table(
        "S1.2",
        "Full grid: sensitivity at target specificity 0.90 and achieved specificity",
        hdr2, rows2, row_labels=labels2,
        note=("Per configuration; sensitivity at target specificity 0.90 "
              "(90th-percentile threshold rule) and achieved specificity, "
              "pooled out-of-fold patient scores."))

    # S1.3
    hdr3 = ["Feature set", "Pooling", "Partition",
            "Slope A", "Slope A-restricted", "Slope B", "Slope C",
            "Intercept A", "Intercept A-restricted", "Intercept B",
            "Intercept C"]
    rows3, labels3 = [], []
    for bb, pl, salt, src, cid in configs:
        cells = [c_lit(bb_label(bb)), c_lit(pool_label(pl)),
                 c_lit(part_label(salt))]
        for arm in ("A", "A_restricted", "B", "C"):
            cells.append(c_num(src, f"arms.{arm}.calibration.slope", 3, cid))
        for arm in ("A", "A_restricted", "B", "C"):
            cells.append(c_num(src, f"arms.{arm}.calibration.intercept", 3, cid))
        rows3.append(cells)
        labels3.append(cid)
    doc.table(
        "S1.3",
        "Full grid: calibration slope and intercept per configuration",
        hdr3, rows3, row_labels=labels3,
        note=("Calibration slope (primary) and intercept (descriptive only; "
              "prevalence differs between cohorts); per configuration."))


# --------------------------------------------------------------------------- #
# S2 mechanism by negative diagnosis
# --------------------------------------------------------------------------- #
def table_s2(doc: Doc):
    fix2 = S("runs/paper0/fix2/tables.json").json()
    fix2_rows = {(r["backbone"], r["pooling"], r["diagnosis"]): r
                 for r in fix2["mechanism_by_negative_diagnosis"]["rows"]}
    hdr = ["Feature set", "Pooling", "Negative diagnosis",
           "n removed", "n retained",
           "AUROC positives vs removed", "AUROC positives vs retained",
           "AUROC contrast", "Mean score removed", "Mean score retained",
           "Mean-score contrast"]
    rows, labels = [], []
    for bb in BB_ORDER:
        for pl in POOLINGS:
            paths = [f"runs/paper0/{TASK[bb]}/out/{bb}__p0-split-{i:02d}__{pl}.json"
                     for i in range(1, 11)]
            srcs = [S(p) for p in paths]
            for diag in ("ACK", "NEV", "SEK"):
                ref_row = fix2_rows[(bb, pl, diag)]
                grp = f"{bb}|{pl}|{diag}"
                base = f"mechanism.by_negative_diagnosis.{diag}."
                # constant counts across partitions
                nr = {jget(s.json(), base + "n_removed") for s in srcs}
                nt = {jget(s.json(), base + "n_retained") for s in srcs}
                assert len(nr) == 1 and len(nt) == 1
                rem_spec = c_agg([(s, base + "auc_pos_vs_removed") for s in srcs],
                                 "mean", 3, grp)
                ret_spec = c_agg([(s, base + "auc_pos_vs_retained") for s in srcs],
                                 "mean", 3, grp)
                msr_spec = c_agg([(s, base + "mean_score_removed") for s in srcs],
                                 "mean", 3, grp)
                mst_spec = c_agg([(s, base + "mean_score_retained") for s in srcs],
                                 "mean", 3, grp)
                # sanity against the fix2 aggregate
                assert abs(_spec_value(rem_spec) -
                           ref_row["auc_pos_vs_removed_mean"]["value"]) < 1e-9
                assert abs(_spec_value(ret_spec) -
                           ref_row["auc_pos_vs_retained_mean"]["value"]) < 1e-9
                assert abs(_spec_value(c_combine(rem_spec, ret_spec, "a_minus_b", 12)) -
                           ref_row["auc_contrast_mean_per_split"]["value"]) < 1e-9
                assert abs(_spec_value(msr_spec) -
                           ref_row["mean_score_removed_mean"]["value"]) < 1e-9
                assert abs(_spec_value(mst_spec) -
                           ref_row["mean_score_retained_mean"]["value"]) < 1e-9
                rows.append([
                    c_lit(bb_label(bb)), c_lit(pool_label(pl)),
                    c_lit(diag),
                    c_int(srcs[0], base + "n_removed", grp),
                    c_int(srcs[0], base + "n_retained", grp),
                    rem_spec, ret_spec,
                    c_combine(rem_spec, ret_spec, "a_minus_b", 4),
                    msr_spec, mst_spec,
                    c_combine(msr_spec, mst_spec, "a_minus_b", 4),
                ])
                labels.append(grp)
    doc.table(
        "S2", "Mechanism by negative diagnosis: all feature sets and poolings",
        hdr, rows, row_labels=labels,
        note=("Arm A patient scores; mean over the ten patient-level "
              "partitions. Negative patient diagnosis = most frequent benign "
              "diagnostic among the patient's images (ties: lexicographically "
              "smallest). AUROC and mean-score contrasts are shown to four "
              "decimal places. The earlier pipeline is supplementary. That "
              "pipeline had been used before the protocol on the previously "
              "used partition; its results on the ten new partitions were "
              "obtained after the protocol was locked."))


# --------------------------------------------------------------------------- #
# S3 negatives kept vs removed
# --------------------------------------------------------------------------- #
P0 = "runs/paper0/fix1-t8/out/p0r8_result.json"


def table_s3(doc: Doc):
    p0 = S(P0)
    G3 = ["kept", "removed", "all_negatives"]
    GL = {"kept": "Retained (kept) negative patients",
          "removed": "Removed negative patients",
          "all_negatives": "All negative patients"}

    # 3.1 cohort counts
    rows, labels = [], []
    for g in G3:
        rows.append([
            c_lit(GL[g]),
            c_int(p0, f"cohort.{'n_kept_negative_patients' if g == 'kept' else 'n_removed_negative_patients' if g == 'removed' else 'n_negative_patients'}",
                  f"cohort|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.n_images_total",
                  f"cohort|{g}"),
        ])
        labels.append(g)
    doc.table("S3.1", "Negative patients and their images: kept vs removed",
              ["Negative-patient group", "Patients", "Images"], rows,
              row_labels=labels,
              note="Descriptive only. Negative patient = patient with at least "
                   "one image and no malignant diagnostic.")

    # 3.2 age bands
    bands = ["<40", "40-49", "50-59", "60-69", "70-79", ">=80",
             "inconsistent", "missing/invalid"]
    hdr = ["Age band"] + [f"{g} n" for g in ["Kept", "Removed", "All negatives"]] \
        + [f"{g} %" for g in ["Kept", "Removed", "All negatives"]]
    rows, labels = [], ["Total (denominator)"] + bands
    cells = [c_lit("Total (denominator)")]
    for g in G3:
        cells.append(c_int(p0, f"tables.age_band.groups.{g}.denominator",
                           f"age|{g}"))
    for g in G3:
        cells.append(c_pct(p0, f"tables.age_band.groups.{g}.denominator",
                           p0, f"tables.age_band.groups.{g}.denominator", 3,
                           f"age|{g}"))
    rows.append(cells)
    for b in bands:
        cells = [c_lit(b)]
        for g in G3:
            cells.append(c_int(p0, f"tables.age_band.groups.{g}.by_band.{b}.n",
                               f"age|{g}"))
        for g in G3:
            cells.append(c_pct(p0, f"tables.age_band.groups.{g}.by_band.{b}.n",
                               p0, f"tables.age_band.groups.{g}.denominator", 3,
                               f"age|{g}"))
        rows.append(cells)
    doc.table("S3.2", "Age bands of negative patients: kept vs removed", hdr,
              rows, row_labels=labels,
              note="Patient-level age; 'inconsistent' = age differs across the "
                   "patient's images; percentages to three decimal places.")

    # 3.3 skin type (Fitzpatrick)
    cats = ["I", "II", "III", "IV", "V", "VI", "inconsistent", "unknown"]
    hdr = ["Skin type (Fitzpatrick)"] + \
        [f"{g} n" for g in ["Kept", "Removed", "All negatives"]] + \
        [f"{g} %" for g in ["Kept", "Removed", "All negatives"]]
    rows, labels = [], ["Total (denominator)"] + cats
    cells = [c_lit("Total (denominator)")]
    for g in G3:
        cells.append(c_int(p0, f"tables.fitzpatrick.groups.{g}.denominator",
                           f"fitz|{g}"))
    for g in G3:
        cells.append(c_pct(p0, f"tables.fitzpatrick.groups.{g}.denominator",
                           p0, f"tables.fitzpatrick.groups.{g}.denominator", 3,
                           f"fitz|{g}"))
    rows.append(cells)
    for cat in cats:
        cells = [c_lit(cat)]
        for g in G3:
            cells.append(c_int(
                p0, f"tables.fitzpatrick.groups.{g}.by_category.{cat}.n",
                f"fitz|{g}"))
        for g in G3:
            cells.append(c_pct(
                p0, f"tables.fitzpatrick.groups.{g}.by_category.{cat}.n",
                p0, f"tables.fitzpatrick.groups.{g}.denominator", 3,
                f"fitz|{g}"))
        rows.append(cells)
    doc.table("S3.3", "Skin type (Fitzpatrick) of negative patients: kept vs removed",
              hdr, rows, row_labels=labels,
              note="Patient-level Fitzpatrick type; numeric codes 1 to 6 map "
                   "to I to VI; 'unknown' = blank or unparseable; "
                   "'inconsistent' = differing mapped values across a "
                   "patient's images.")

    # 3.4 region (image level)
    regions = list(p0.json()["tables"]["region"]["image_level"]["groups"][
        "all_negatives"]["all"]["by_region"].keys())
    hdr = ["Region (image-level)"] + \
        [f"{g} images" for g in ["Kept", "Removed", "All negatives"]] + \
        [f"{g} %" for g in ["Kept", "Removed", "All negatives"]]
    rows, labels = [], ["Total (denominator)"] + regions
    cells = [c_lit("Total (denominator)")]
    for g in G3:
        cells.append(c_int(p0, f"tables.region.image_level.groups.{g}.all.denominator",
                           f"region|{g}"))
    for g in G3:
        cells.append(c_pct(p0, f"tables.region.image_level.groups.{g}.all.denominator",
                           p0, f"tables.region.image_level.groups.{g}.all.denominator",
                           3, f"region|{g}"))
    rows.append(cells)
    for reg in regions:
        cells = [c_lit(reg)]
        for g in G3:
            cells.append(c_int(
                p0, f"tables.region.image_level.groups.{g}.all.by_region.{reg}.n",
                f"region|{g}"))
        for g in G3:
            cells.append(c_pct(
                p0, f"tables.region.image_level.groups.{g}.all.by_region.{reg}.n",
                p0, f"tables.region.image_level.groups.{g}.all.denominator",
                3, f"region|{g}"))
        rows.append(cells)
    doc.table("S3.4", "Anatomical region of negative-patient images: kept vs removed",
              hdr, rows, row_labels=labels,
              note="Image-level counts over all images of the negative patients "
                   "in each group; percentages to three decimal places.")

    # 3.5 images per patient
    bins = ["1", "2", "3", "4", "5-9", ">=10"]
    hdr = ["Images per patient"] + [f"{g} n" for g in ["Kept", "Removed", "All negatives"]] \
        + [f"{g} %" for g in ["Kept", "Removed", "All negatives"]]
    rows, labels = [], ["Total (denominator)"] + bins
    cells = [c_lit("Total (denominator)")]
    for g in G3:
        cells.append(c_int(p0, f"tables.images_per_patient.groups.{g}.denominator",
                           f"ipp|{g}"))
    for g in G3:
        cells.append(c_pct(p0, f"tables.images_per_patient.groups.{g}.denominator",
                           p0, f"tables.images_per_patient.groups.{g}.denominator",
                           3, f"ipp|{g}"))
    rows.append(cells)
    for b in bins:
        cells = [c_lit(b)]
        for g in G3:
            cells.append(c_int(p0, f"tables.images_per_patient.groups.{g}.bins.{b}.n",
                               f"ipp|{g}"))
        for g in G3:
            cells.append(c_pct(p0, f"tables.images_per_patient.groups.{g}.bins.{b}.n",
                               p0, f"tables.images_per_patient.groups.{g}.denominator",
                               3, f"ipp|{g}"))
        rows.append(cells)
    doc.table("S3.5", "Images per patient: kept vs removed", hdr, rows,
              row_labels=labels,
              note="Patient-level image counts (all images of the patient).")

    hdr = ["Negative-patient group", "Patients", "Images", "Biopsied images",
           "Non-biopsied images", "Min", "Median", "Mean", "Max"]
    rows, labels = [], []
    for g in G3:
        rows.append([
            c_lit(GL[g]),
            c_int(p0, f"tables.images_per_patient.groups.{g}.n_patients",
                  f"ipps|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.n_images_total",
                  f"ipps|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.n_images_biopsied_total",
                  f"ipps|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.n_images_non_biopsied_total",
                  f"ipps|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.min", f"ipps|{g}"),
            c_num(p0, f"tables.images_per_patient.groups.{g}.median", 3, f"ipps|{g}"),
            c_num(p0, f"tables.images_per_patient.groups.{g}.mean", 3, f"ipps|{g}"),
            c_int(p0, f"tables.images_per_patient.groups.{g}.max", f"ipps|{g}"),
        ])
        labels.append(g)
    doc.table("S3.6", "Images per patient: summary statistics", hdr, rows,
              row_labels=labels,
              note="Exact min/median/mean/max over patients; totals over images.")

    # 3.7 image size per patient
    dims = [("width", "Width (px)"), ("height", "Height (px)"),
            ("area_px", "Area (px^2)")]
    hdr = ["Dimension", "Negative-patient group", "Images", "Min", "Median",
           "Mean", "Max"]
    rows, labels = [], []
    for dimkey, dimlabel in dims:
        for g in G3:
            base = f"tables.image_size_per_patient.groups.{g}.size_distribution.{dimkey}"
            grp = f"size|{dimkey}|{g}"
            rows.append([
                c_lit(dimlabel), c_lit(GL[g]),
                c_int(p0, base + ".n", grp),
                c_num(p0, base + ".min", 3, grp),
                c_num(p0, base + ".median", 3, grp),
                c_num(p0, base + ".mean", 3, grp),
                c_num(p0, base + ".max", 3, grp),
            ])
            labels.append(f"{dimkey}|{g}")
    doc.table("S3.7", "Image size per patient: width, height and area", hdr, rows,
              row_labels=labels,
              note="Image header dimensions of all images of the negative "
                   "patients in each group; mean and median to three decimals.")

    hdr = ["Negative-patient group", "Patients", "One image size n",
           "One image size %", "Mixed image sizes n", "Mixed image sizes %",
           "Distinct sizes min", "Distinct sizes median", "Distinct sizes mean",
           "Distinct sizes max"]
    rows, labels = [], []
    for g in G3:
        base = f"tables.image_size_per_patient.groups.{g}"
        grp = f"size2|{g}"
        rows.append([
            c_lit(GL[g]),
            c_int(p0, base + ".n_patients", grp),
            c_int(p0, base + ".patients_one_size.n", grp),
            c_pct(p0, base + ".patients_one_size.n", p0, base + ".n_patients", 3, grp),
            c_int(p0, base + ".patients_mixed_sizes.n", grp),
            c_pct(p0, base + ".patients_mixed_sizes.n", p0, base + ".n_patients", 3, grp),
            c_int(p0, base + ".distinct_sizes_per_patient.min", grp),
            c_num(p0, base + ".distinct_sizes_per_patient.median", 3, grp),
            c_num(p0, base + ".distinct_sizes_per_patient.mean", 3, grp),
            c_int(p0, base + ".distinct_sizes_per_patient.max", grp),
        ])
        labels.append(g)
    doc.table("S3.8", "Distinct image sizes per patient: kept vs removed", hdr,
              rows, row_labels=labels,
              note="One image size = all the patient's images have the same "
                   "width and height; mixed = more than one size.")

    hdr = ["Rank", "Negative-patient group", "Width", "Height", "Images", "% of group images"]
    rows, labels = [], []
    for g in G3:
        for k in range(3):
            base = f"tables.image_size_per_patient.groups.{g}.common_sizes.top.{k}"
            grp = f"size3|{g}|{k}"
            rows.append([
                c_lit(["Top 1", "Top 2", "Top 3"][k]), c_lit(GL[g]),
                c_int(p0, base + ".width", grp),
                c_int(p0, base + ".height", grp),
                c_int(p0, base + ".n", grp),
                c_pct(p0, base + ".n", p0,
                      f"tables.image_size_per_patient.groups.{g}.denominator_images",
                      3, grp),
            ])
            labels.append(f"{g}|{k}")
    doc.table("S3.9", "Most common image sizes per group", hdr, rows,
              row_labels=labels,
              note="Three most common (width, height) image sizes in each group.")

    # 3.10 device fields
    hdr = ["Device or camera metadata item", "Count"]
    rows = [[
        c_lit("Metadata columns checked"),
        c_int(p0, "tables.image_size_device.n_metadata_columns", "device")],
        [c_lit("Device or camera fields matched"),
         c_int(p0, "tables.image_size_device.device_fields.n_matched_columns",
               "device")],
    ]
    doc.table("S3.10", "Device or camera fields in the image metadata", hdr, rows,
              note="The metadata table contains no device or camera fields.")


# --------------------------------------------------------------------------- #
# S4 duplicate sensitivity analyses
# --------------------------------------------------------------------------- #
def table_s4(doc: Doc):
    # S4.1 36 cells
    hdr = ["Analysis", "Feature set", "pHash threshold", "Pooling",
           "AUROC A", "AUROC A-restricted", "AUROC B", "AUROC C",
           "Δ<sub>select</sub>", "Δ<sub>images</sub>", "Δ<sub>train</sub>",
           "Patients after", "Patients dropped", "Images after",
           "Images dropped", "Positive-to-negative label changes"]
    a_lab = {"group_aware": "Group-aware folds",
             "duplicate_collapsed": "Duplicate-collapsed data"}
    rows, labels = [], []
    for an in ("group_aware", "duplicate_collapsed"):
        for bb in BB_PROTOCOL:
            for t in (6, 8, 10):
                for pl in POOLINGS:
                    rel = (f"runs/paper0/fix1-t7/out/cells/"
                           f"{an}__{bb}__t{t}__{pl}.json")
                    src = S(rel)
                    cid = f"{an}__{bb}__t{t}__{pl}"
                    rows.append([
                        c_lit(a_lab[an]), c_lit(bb_label(bb)),
                        c_int(src, "threshold", cid), c_lit(pool_label(pl)),
                        c_num(src, "arms.A.auroc", 3, cid),
                        c_num(src, "arms.A_restricted.auroc", 3, cid),
                        c_num(src, "arms.B.auroc", 3, cid),
                        c_num(src, "arms.C.auroc", 3, cid),
                        c_gap(src, "primary_delta_select.point", cid),
                        c_gap(src, "secondary_deltas.delta_images.point", cid),
                        c_gap(src, "secondary_deltas.delta_train.point", cid),
                        c_int(src, "cohort_counts.n_patients_after", cid),
                        c_int(src, "cohort_counts.n_patients_dropped", cid),
                        c_int(src, "cohort_counts.n_images_after", cid),
                        c_int(src, "cohort_counts.n_images_dropped", cid),
                        c_int(src, "cohort_counts.n_patient_label_changes_vs_original_cohort",
                              cid),
                    ])
                    labels.append(cid)
    doc.table(
        "S4.1", "Duplicate sensitivity analyses: all 36 cells", hdr, rows,
        row_labels=labels,
        note=("Group-aware folds and duplicate-collapsed data at pHash Hamming "
              "thresholds 6, 8 and 10 for the three protocol encoders and both "
              "poolings, on a single patient-level partition (point estimates "
              "only; no confidence interval is defined for single-partition "
              "cells)."))

    # S4.2 grouped inner rerun
    g_path = "runs/paper0/p0-fix5c/out/dup_inner_grouped.json"
    g = S(g_path)
    gj = g.json()
    order = {(bb, t, pl): i for i, (bb, t, pl) in enumerate(
        [(r["backbone"], int(r["threshold"]), r["pooling"])
         for r in gj["rows"]])}
    hdr = ["Feature set", "pHash threshold", "Pooling",
           "Δ<sub>select</sub>, original", "Δ<sub>select</sub>, grouped inner folds", "Change",
           "Δ<sub>train</sub>, original", "Δ<sub>train</sub>, grouped inner folds", "Change"]
    rows, labels = [], []
    for bb in BB_PROTOCOL:
        for t in (8, 10):
            for pl in POOLINGS:
                i = order[(bb, t, pl)]
                grp = f"grouped|{bb}|t{t}|{pl}"
                rows.append([
                    c_lit(bb_label(bb)),
                    c_int(g, f"rows.{i}.threshold", grp),
                    c_lit(pool_label(pl)),
                    c_gap(g, f"rows.{i}.fix1_t7.delta_select", grp),
                    c_gap(g, f"rows.{i}.new.delta_select", grp),
                    c_gap(g, f"rows.{i}.difference_new_minus_fix1.delta_select", grp),
                    c_gap(g, f"rows.{i}.fix1_t7.delta_train", grp),
                    c_gap(g, f"rows.{i}.new.delta_train", grp),
                    c_gap(g, f"rows.{i}.difference_new_minus_fix1.delta_train", grp),
                ])
                labels.append(f"{bb}|t{t}|{pl}")
    doc.table(
        "S4.2",
        "Post-protocol analysis: grouped inner folds for the duplicate sensitivity analyses",
        hdr, rows, row_labels=labels,
        note=("Group-aware duplicate sensitivity cells rerun with inner "
              "cross-validation folds also grouped by duplicate component "
              "(thresholds 8 and 10 only; threshold 6 was not rerun). Change = "
              "grouped inner folds minus original; gaps to four decimal "
              "places."))

    # S4.3 collapse counts
    ca_path = "runs/paper0/p0-fix5c/out/collapse_audit.json"
    ca = S(ca_path)
    caj = ca.json()
    hdr = ["pHash threshold", "Collapse groups", "Largest component (images)",
           "Patients before", "Patients after", "Patients dropped",
           "Images before", "Images after", "Images dropped",
           "Positive-to-negative label changes",
           "Negative-to-positive label changes", "Positive patients after"]
    rows, labels = [], []
    for t in (6, 8, 10):
        base = f"by_threshold.{t}."
        grp = f"collapse|t{t}"
        rows.append([
            c_int(ca, base + "threshold", grp),
            c_int(ca, base + "n_collapse_groups", grp),
            c_int(ca, base + "largest_component_size", grp),
            c_int(ca, base + "n_patients_before", grp),
            c_int(ca, base + "n_patients_after", grp),
            c_int(ca, base + "n_patients_dropped", grp),
            c_int(ca, base + "n_images_before", grp),
            c_int(ca, base + "n_images_after", grp),
            c_int(ca, base + "n_images_dropped", grp),
            c_int(ca, base + "n_positive_to_negative", grp),
            c_int(ca, base + "n_negative_to_positive", grp),
            c_int(ca, base + "n_positive_patients_after", grp),
        ])
        labels.append(f"t{t}")
    doc.table(
        "S4.3", "Post-protocol analysis: duplicate collapse audit counts",
        hdr, rows, row_labels=labels,
        note=("Aggregate counts only (sizes and label-flip counts; no patient, "
              "lesion or image identifiers). Collapse groups are the connected "
              "components of exact duplicates and pHash pairs at each "
              "threshold."))


# --------------------------------------------------------------------------- #
# S5 encoder provenance
# --------------------------------------------------------------------------- #
def table_s5(doc: Doc):
    MAN = {
        "dinov2ref": "runs/paper0/fix1-t1/out/p0f1_manifest.json",
        "clip": "runs/paper0/rob-t1/out/p0r1_manifest.json",
        "convnext": "runs/paper0/rob-t2/out/p0r2_manifest.json",
        "dinov2cx11": "runs/paper0/rob-t3/out/p0r3_manifest.json",
    }
    EXPECT_SHA = {
        "dinov2ref": "65d7266e210585e97d5cc0600077997a8406960bed02a504a18981c7c04fb9d1",
        "clip": "b2dddd2737aceefa37046ff27ab98d93f26c32bca8953fae8b1acf41ad039a6a",
        "convnext": "03e6ec9bf0d72a1d9d3d0e19d8553029ad2433d9769f92138c931fc06160e209",
        "dinov2cx11": "30d7c6d70df1565b7569af122773f0b5d310c9bf813ca1ec3b40d21121c1039e",
    }
    for bb, p in MAN.items():
        assert S(p).sha256 == EXPECT_SHA[bb], bb
    man = {bb: S(p) for bb, p in MAN.items()}

    prep = {
        "dinov2ref": (
            "Shortest-edge resize 256, 224x224 centre crop, RGB, rescale to "
            "[0, 1], mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); "
            "CLS pooler output.",
            ["shortest_edge", "256", "224", "0.485", "0.456", "0.406",
             "0.229", "0.224", "0.225", "cls_pooler_output"]),
        "clip": (
            "Shortest-edge resize 224, 224x224 centre crop, RGB, rescale to "
            "[0, 1], mean (0.48145466, 0.4578275, 0.40821073), std "
            "(0.26862954, 0.26130258, 0.27577711); pooler output.",
            ["shortest_edge", "224", "0.48145466", "0.4578275", "0.40821073",
             "0.26862954", "0.26130258", "0.27577711", "pooler_output"]),
        "convnext": (
            "timm transform: resize 256 bicubic, centre crop 224x224, tensor, "
            "mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); global "
            "average pool then flatten (pre-classifier, pre_logits).",
            ["Resize(size=256", "CenterCrop(size=(224, 224))", "0.485",
             "0.456", "0.406", "0.229", "0.224", "0.225", "pre_logits"]),
        "dinov2cx11": (
            "PIL resize to 224x224 (squash), scale to [0, 1], mean (0.485, "
            "0.456, 0.406), std (0.229, 0.224, 0.225); global mean over 16x16 "
            "patch tokens.",
            ["resize((224, 224))", "0.485", "0.456", "0.406", "0.229", "0.224",
             "0.225", "16x16", "embedding_dim"]),
    }
    hdr = ["Feature set", "Model identifier", "Revision", "Weight sha256",
           "Output dimension", "Pooling / output", "Preprocessing", "Licence"]
    rows, labels = [], []
    for bb in BB_ORDER:
        m = man[bb]
        grp = f"manifest|{bb}"
        if bb == "dinov2cx11":
            model = c_text(m, "model", grp)
            rev = c_text(m, "revision", grp)
            wsha = c_text(m, "weights_sha256", grp)
            dim = c_int(m, "preprocessing.embedding_dim", grp)
            pool = c_text(m, "preprocessing.pooling", grp)
            lic = c_text(m, "licence", grp)
        else:
            model = c_text(m, "model_id", grp)
            rev = c_text(m, "hf_revision", grp)
            wsha = c_text(m, "weight_sha256", grp)
            dim = c_int(m, "dim", grp)
            pool = c_text(m, "pooling", grp)
            lic = c_text(m, "model_licence", grp)
        disp, toks = prep[bb]
        prep_cell = c_summary(disp, m, toks, grp)
        rows.append([c_lit(bb_label(bb)), model, rev, wsha, dim, pool,
                     prep_cell, lic])
        labels.append(bb)
    doc.table(
        "S5.1", "Encoder identifiers, revisions, weights, output dimension, "
        "preprocessing and licence", hdr, rows, row_labels=labels,
        note=("Read from the four feature-extraction manifests. Preprocessing "
              "is a summary of the processor configuration in each manifest. "
              "The earlier pipeline is supplementary. That pipeline had been "
              "used before the protocol on the previously used partition; its "
              "results on the ten new partitions were obtained after the "
              "protocol was locked."))

    hdr2 = ["Feature set", "Software versions recorded in the manifest"]
    rows2, labels2 = [], []
    for bb in BB_ORDER:
        m = man[bb]
        grp = f"manifest|{bb}"
        if bb == "dinov2cx11":
            rows2.append([c_lit(bb_label(bb)),
                          c_lit("Not recorded in the manifest.")])
        else:
            lv = m.json()["library_versions"]
            parts = [f"{k} {v}" for k, v in sorted(lv.items())]
            disp = "; ".join(parts)
            rows2.append([c_lit(bb_label(bb)),
                          c_src_text(disp, [m], group=grp)])
        labels2.append(bb)
    doc.table("S5.2", "Software versions per encoder manifest", hdr2, rows2,
              row_labels=labels2,
              note="Library and Python versions recorded in each manifest.")


# --------------------------------------------------------------------------- #
# S6 deviations 1-10 (sanitised)
# --------------------------------------------------------------------------- #
def table_s6(doc: Doc):
    dev_path = "paper0/DEVIATIONS.md"
    dev = S(dev_path)
    raw_rows = []
    for line in dev.text.splitlines():
        if line.startswith("|") and not line.startswith("| #"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 6 and cells[0].isdigit():
                raw_rows.append(cells)
    assert len(raw_rows) >= 15
    raw_rows = raw_rows[:15]

    def sanitise(s: str) -> str:
        subs = [
            ("The robustness grid's DINOv2 arms (rob-t5/6/7) used the pre-existing cx-11 feature file",
             "The robustness grid's DINOv2 arms (three robustness runs) used the pre-existing earlier-pipeline feature file"),
            ("Grid results on the cx-11 features", "Grid results on the earlier-pipeline features"),
            ("The cx-11 features predate", "The earlier-pipeline features predate"),
            ("grid results on the cx-11 features", "grid results on the earlier-pipeline features"),
            ("(rob-t5/6/7)", "(the three DINOv2 robustness runs)"),
            ("Mirror-provenance audit (p0-audit-t10, §2/§9)", "The mirror-provenance audit (§2/§9)"),
            ("The fix1 reruns (runs/paper0/fix1-*) supersede the round-1 rob-* grid for all reporting. Round-1 outputs are kept as an audit trail. The cx-11 DINOv2 pipeline and b3-fold results keep the SEEN label.",
             "The primary reruns supersede the round-1 grid for all reporting. Round-1 outputs are kept as an audit trail. The earlier-pipeline results and the exploratory partition keep the SEEN label."),
            ("(PROTOCOL.md:71)", "(the protocol)"),
            ("They were not produced in fix1–fix4, and DRAFT-v1..v4 did not disclose the omission. They will now be produced (task p0-fix5c), descriptive only, with no inference.",
             "They were not produced in the primary and secondary analyses, and earlier drafts did not disclose the omission. They will now be produced (post-protocol analysis), descriptive only, with no inference."),
            ("(runs/reports/brainstorm-paper0-hostile-review.md, B5)", "B5"),
            ("(task p0-fix5a/c)", "(post-protocol analysis tasks)"),
            ("(task p0-fix6a)", "(a post-protocol analysis task)"),
            ("The verified fix5a result (gap", "The verified Arm C result (gap"),
            ("all fix1–fix5 results had been seen", "all earlier results had been seen"),
            ("PROTOCOL §4.2 says", "The protocol §4.2 says"),
            ("PROTOCOL §2 and §6 say", "The protocol §2 and §6 say"),
            ("PROTOCOL §4.2 promised", "The protocol §4.2 promised"),
            ("(runs/tasks/p0-fix6a.md, written before the run)",
             "(written before the run)"),
        ]
        for a, b in subs:
            s = s.replace(a, b)
        # typography only: real subscripts/superscripts for the delta notation
        s = s.replace("Δ_select^A", "Δ<sub>select</sub><sup>A</sup>")
        s = s.replace("Δ_select", "Δ<sub>select</sub>")
        s = s.replace("Δ^S", "Δ<sup>S</sup>").replace("Δ^C", "Δ<sup>C</sup>").replace("Δ^A", "Δ<sup>A</sup>")
        return s

    bad = re.compile(r"runs/|fix1|fix5|fix6|p0-|rob-|cx-11|(?<!POST-)PROTOCOL|\.md\b|task p0-")
    hdr = ["#", "Date (UTC)", "Change", "Reason",
           "Results seen when decided?", "Protocol version"]
    rows, labels = [], []
    for r in raw_rows:
        cells = [sanitise(x) for x in r]
        for c in cells:
            assert not bad.search(c), (c[:80], bad.search(c).group(0))
        rows.append([c_src_text(x, [dev], group="deviations") for x in cells])
        labels.append(f"deviation {r[0]}")
    doc.table(
        "S6", "Deviations 1 to 15 from the frozen protocol", hdr, rows,
        row_labels=labels,
        note=("In this table, 'master-reviewer', 'reviewer', 'external "
              "reviewer' and 'worker' are AI agents, not people. Wording as "
              "recorded in the deviations record, with internal file paths "
              "and task identifiers omitted (no other change)."))


# --------------------------------------------------------------------------- #
# S7 per-arm secondary metrics and fixed-threshold operating point
# --------------------------------------------------------------------------- #
def table_s7(doc: Doc):
    fix3 = S("runs/paper0/fix3/arm_metrics.json").json()
    cells = fix3["cells"]
    assert len(cells) == 32
    for cell in cells:
        for m, mv in cell["metrics"].items():
            assert len(mv["sources"]) == 10
            vals = []
            for sc in mv["sources"]:
                v = jget(S(sc["path"]).json(), sc["json_path"])
                assert abs(v - sc["value"]) < 1e-15
                vals.append(v)
            assert abs(sum(vals) / 10 - mv["mean"]) < 1e-12
            assert abs(min(vals) - mv["min"]) < 1e-15
            assert abs(max(vals) - mv["max"]) < 1e-15

    arm_lab = {"A": "Arm A", "A_restricted": "Arm A-restricted",
               "B": "Arm B", "C": "Arm C"}

    # S7.1 AUROC and AUPRC
    hdr = ["Feature set", "Pooling", "Arm", "AUROC mean", "AUROC min",
           "AUROC max", "AUPRC mean", "AUPRC min", "AUPRC max",
           "AUPRC prevalence baseline"]
    rows, labels = [], []
    for cell in cells:
        cid = cell["cell_id"]
        grp = f"metric|{cid}"
        pairs = {m: [(S(sc["path"]), sc["json_path"])
                     for sc in cell["metrics"][m]["sources"]]
                 for m in cell["metrics"]}
        row = [c_lit(bb_label(cell["backbone"])), c_lit(pool_label(cell["pooling"])),
               c_lit(arm_lab[cell["arm"]])]
        for m in ("auroc", "auprc"):
            for op in ("mean", "min", "max"):
                row.append(c_agg(pairs[m], op, 3, grp))
        row.append(c_agg(pairs["auprc_prevalence_baseline"], "mean", 3, grp))
        rows.append(row)
        labels.append(cid)
    doc.table(
        "S7.1", "Per-arm AUROC and AUPRC (all cells)", hdr, rows,
        row_labels=labels,
        note=("All 32 cells (4 feature sets x 2 poolings x 4 arms). Mean, "
              "minimum and maximum over the ten patient-level partitions of "
              "pooled out-of-fold patient scores. AUPRC prevalence baseline is "
              "the cohort prevalence for the arm."))

    # S7.2 operating point + calibration
    hdr = ["Feature set", "Pooling", "Arm",
           "Sens. at spec. 0.90 mean", "min", "max",
           "Achieved spec. mean", "min", "max",
           "Calibration slope mean", "min", "max",
           "Calibration intercept mean", "min", "max"]
    rows, labels = [], []
    for cell in cells:
        cid = cell["cell_id"]
        grp = f"metric|{cid}"
        pairs = {m: [(S(sc["path"]), sc["json_path"])
                     for sc in cell["metrics"][m]["sources"]]
                 for m in cell["metrics"]}
        row = [c_lit(bb_label(cell["backbone"])), c_lit(pool_label(cell["pooling"])),
               c_lit(arm_lab[cell["arm"]])]
        for m in ("sensitivity", "achieved_specificity", "calibration_slope",
                  "calibration_intercept"):
            for op in ("mean", "min", "max"):
                row.append(c_agg(pairs[m], op, 3, grp))
        rows.append(row)
        labels.append(cid)
    doc.table(
        "S7.2", "Per-arm operating point and calibration (all cells)", hdr, rows,
        row_labels=labels,
        note=("Sensitivity at target specificity 0.90 (90th-percentile "
              "threshold rule), achieved specificity, calibration slope "
              "(primary) and intercept (descriptive); mean, minimum and "
              "maximum over the ten patient-level partitions."))

    # S7.3 fixed-threshold post-protocol
    f5_path = "runs/paper0/p0-fix5a/out/fix5a_results.json"
    f5 = S(f5_path)
    hdr = ["Feature set", "Pooling",
           "Mean threshold, Arm A", "Mean threshold, Arm A-restricted",
           "Sensitivity, Arm A at Arm A threshold",
           "Specificity, Arm A at Arm A threshold",
           "Sensitivity, Arm A-restricted at Arm A threshold",
           "Specificity, Arm A-restricted at Arm A threshold",
           "Sensitivity, Arm A-restricted at own threshold",
           "Specificity, Arm A-restricted at own threshold",
           "Specificity, retained negatives at Arm A threshold"]
    keys = ["mean_threshold_A", "mean_threshold_A_restricted",
            "arm_A_sensitivity_at_A_threshold",
            "arm_A_specificity_at_A_threshold",
            "arm_A_restricted_sensitivity_at_A_threshold",
            "arm_A_restricted_specificity_at_A_threshold",
            "arm_A_restricted_sensitivity_at_own_threshold",
            "arm_A_restricted_specificity_at_own_threshold",
            "retained_negatives_specificity_at_A_threshold"]
    rows, labels = [], []
    for bb in BB_PROTOCOL:
        for pl in POOLINGS:
            enc = f"{bb}__{pl}"
            grp = f"threshold|{enc}"
            row = [c_lit(bb_label(bb)), c_lit(pool_label(pl))]
            for k in keys:
                row.append(c_num(
                    f5, f"item3_fixed_threshold_operating.{enc}.mean_over_partitions.{k}",
                    3, grp))
            rows.append(row)
            labels.append(enc)
    doc.table(
        "S7.3",
        "Post-protocol analysis: fixed-threshold operating point",
        hdr, rows, row_labels=labels,
        note=("Means over the ten patient-level partitions. Arm A's per-fold "
              "90th-percentile thresholds are applied to Arm A-restricted "
              "patient scores; the retained-negative specificity equals the "
              "Arm A-restricted specificity at Arm A thresholds because the "
              "patient scores are identical. Thresholds and rates to three "
              "decimal places."))


# --------------------------------------------------------------------------- #
# S8 results seen before the protocol (cx-11)
# --------------------------------------------------------------------------- #
def table_s8(doc: Doc):
    p = "runs/sandbox/cx-11/out/out/cx11_result.json"
    src = S(p)
    assert src.sha256 == "154bfafca32215a5659c7a2026e41699dbbb0dc9866dfeac115bedbd9b7806e8"
    arm_desc = {
        "A": "Train and evaluate on all images",
        "A_restricted": "Arm A's fits, all images of the biopsied patients",
        "B": "Arm A's fits, evaluated on biopsied images only",
        "C": "Train and evaluate on biopsied images only",
    }
    arm_lab = {"A": "Arm A", "A_restricted": "Arm A-restricted",
               "B": "Arm B", "C": "Arm C"}
    hdr = ["Arm", "Description", "Patients", "Images", "AUROC", "CI low",
           "CI high"]
    rows, labels = [], []
    for arm in ("A", "A_restricted", "B", "C"):
        grp = f"cx11|{arm}"
        base = f"arms.{arm}."
        rows.append([
            c_lit(arm_lab[arm]), c_lit(arm_desc[arm]),
            c_int(src, base + "n_patients", grp),
            c_int(src, base + "n_images", grp),
            c_num(src, base + "auroc", 3, grp),
            c_num(src, base + "ci.0", 3, grp),
            c_num(src, base + "ci.1", 3, grp),
        ])
        labels.append(arm)
    doc.table(
        "S8.1",
        "Results seen before the protocol: exploratory partition, earlier "
        "DINOv2 pipeline", hdr, rows, row_labels=labels,
        note=("Single exploratory partition and the earlier DINOv2 feature "
              "pipeline (squash resize to 224x224, mean of patch tokens). "
              "Bootstrap: 2,000 draws, seed 0. Seen before the protocol and "
              "never used as a primary estimate."))

    hdr2 = ["Paired difference", "Point", "CI low", "CI high"]
    diffs = [("B_minus_C", "B minus C"),
             ("A_restricted_minus_B", "A-restricted minus B"),
             ("A_restricted_minus_C", "A-restricted minus C")]
    rows2, labels2 = [], []
    for k, lab in diffs:
        grp = f"cx11|{k}"
        base = f"paired_bootstrap_common_patients.deltas.{k}."
        rows2.append([
            c_lit(lab),
            c_gap(src, base + "point", grp),
            c_gap(src, base + "ci.0", grp),
            c_gap(src, base + "ci.1", grp),
        ])
        labels2.append(k)
    doc.table(
        "S8.2",
        "Results seen before the protocol: paired differences on the common "
        "783-patient panel", hdr2, rows2, row_labels=labels2,
        note=("Paired patient-cluster bootstrap differences (2,000 draws, "
              "seed 0), shown to four decimal places."))

    # S8.3 earlier baseline and inner-loop pooling comparison
    b3p = "runs/sandbox/phoneskin-pad20/step3-eval-2026-12-17/out/metrics.json"
    b3 = S(b3p)
    cx10p = "runs/sandbox/cx-10/out/out/cx10_result.json"
    cx10 = S(cx10p)
    hdr3 = ["Analysis", "Patients", "AUROC", "CI low", "CI high"]
    rows3, labels3 = [], []
    grp = "b3|baseline_all"
    base = "clauses.clause1_clean_patient."
    rows3.append([
        c_lit("First baseline, all patients"),
        c_int(b3, base + "n_patients", grp),
        c_num(b3, base + "auroc", 3, grp),
        c_num(b3, base + "ci.0", 3, grp),
        c_num(b3, base + "ci.1", 3, grp),
    ])
    labels3.append("baseline_all")
    grp = "b3|baseline_biopsied"
    base = "disclosure.biopsy_sensitivity_descriptive_only."
    rows3.append([
        c_lit("First baseline, biopsied patients only (descriptive)"),
        c_int(b3, base + "n_patients", grp),
        c_num(b3, base + "auroc", 3, grp),
        c_num(b3, base + "ci.0", 3, grp),
        c_num(b3, base + "ci.1", 3, grp),
    ])
    labels3.append("baseline_biopsied")
    for armkey, lab in (
            ("M_inner_max_outer_max",
             "Pooling comparison, inner-max (outer max)"),
            ("R_reproduction_inner_mean_outer_max",
             "Pooling comparison, inner-mean (outer max)")):
        grp = f"cx10|{armkey}"
        base = f"arms.{armkey}."
        rows3.append([
            c_lit(lab),
            c_int(cx10, "data.n_patients", grp),
            c_num(cx10, base + "auroc", 3, grp),
            c_num(cx10, base + "ci.0", 3, grp),
            c_num(cx10, base + "ci.1", 3, grp),
        ])
        labels3.append(armkey)
    doc.table(
        "S8.3",
        "Earlier baseline and inner-loop pooling comparison (seen before the "
        "four-arm exploratory analysis)", hdr3, rows3, row_labels=labels3,
        note=("Before the four-arm exploratory analysis, we had examined an "
              "earlier baseline and a comparison of inner-loop pooling rules "
              "on the same data. The baseline's internal timestamp was "
              "18:10:00 UTC on 17 December 2026, after the data mirror began "
              "at 18:09:46 UTC. Its recorded file modification time was "
              "18:00:40 UTC. These are local records without an independent "
              "timestamp. The original file was retained unchanged. The "
              "pooling comparison preceded our choice of maximum pooling for "
              "the primary analysis. The two pooling rules selected the same "
              "lambda in all five folds and gave an identical AUROC."))

    # S8.4 timing record of the first baseline
    tnp = "runs/paper0/audit/t8/timing_note.json"
    tn = S(tnp)
    hdr4 = ["Timing record", "Value (UTC)"]
    recs = [("Internal timestamp field (frozen_utc)",
             "related_times_utc.json_frozen_utc"),
            ("Data mirror start", "related_times_utc.mirror_start"),
            ("Recorded file modification time",
             "related_times_utc.frozen_file_mtime"),
            ("First scoring run", "related_times_utc.first_scoring")]
    rows4, labels4 = [], []
    for lab, key in recs:
        rows4.append([c_lit(lab), c_text(tn, key, "timing")])
        labels4.append(key)
    doc.table(
        "S8.4", "Timing record of the first baseline", hdr4, rows4,
        row_labels=labels4,
        note=("The internal timestamp field post-dates the data mirror start "
              "and the recorded file modification time. The modification time "
              "is a local record and weaker evidence than an external record; "
              "the original frozen file was retained unchanged."))


# --------------------------------------------------------------------------- #
# S9 subgroups by region and skin type (post-protocol, descriptive)
# --------------------------------------------------------------------------- #
def table_s9(doc: Doc):
    p = "runs/paper0/p0-fix5c/out/subgroups.json"
    src = S(p)
    sub = src.json()
    ra = sub["tables"]["region_auroc"]
    fitz = sub["tables"]["fitzpatrick_auroc_biopsied_cohort"]
    assert sub["settings"]["region_min_pos"] == 10
    assert sub["settings"]["region_min_neg"] == 10

    def auroc_cells(prefix, grpbase):
        out = []
        for bb in BB_PROTOCOL:
            base = f"{prefix}.by_backbone.{bb}."
            out += [c_num(src, base + "auroc", 3, f"{grpbase}|{bb}"),
                    c_interval(src, base + "ci.0", src, base + "ci.1", 3,
                               f"{grpbase}|{bb}")]
        return out

    hdr = ["Region", "Positives", "Negatives",
           "DINOv2-B/14 reference AUROC", "DINOv2-B/14 reference 95% CI",
           "CLIP ViT-B/16 AUROC", "CLIP ViT-B/16 95% CI",
           "ConvNeXt-Base AUROC", "ConvNeXt-Base 95% CI"]
    for arm_key, arm_lab in (("A", "Arm A"), ("A_restricted", "Arm A-restricted")):
        cells = ra[arm_key]["cells"]
        rows, labels = [], []
        for reg in list(cells.keys()):
            prefix = f"tables.region_auroc.{arm_key}.cells.{reg}"
            grpbase = f"region|{arm_key}|{reg}"
            row = [c_lit(reg),
                   c_int(src, prefix + ".n_pos", grpbase),
                   c_int(src, prefix + ".n_neg", grpbase)]
            row += auroc_cells(prefix, grpbase)
            rows.append(row)
            labels.append(reg)
        doc.table(
            f"S9.{'1' if arm_key == 'A' else '2'}",
            f"Post-protocol analysis: subgroup AUROC by anatomical region, {arm_lab} (max pooling)",
            hdr, rows, row_labels=labels,
            note=("Descriptive only; mean over the ten patient-level partitions "
                  "with 95% percentile bootstrap CI (5,000 draws, seed 20261220). "
                  "Only cells with at least ten positive and ten negative "
                  "patients are shown; 'other' pools the regions listed by "
                  "count in Table S9.3."))

    # S9.3 suppressed region cells by count
    hdr = ["Arm", "Region", "Positives", "Negatives"]
    rows, labels = [], []
    for arm_key, arm_lab in (("A", "Arm A"), ("A_restricted", "Arm A-restricted")):
        collapsed = ra[arm_key]["collapsed_regions"]
        counts = ra[arm_key]["region_counts_in_arm"]
        for reg in collapsed:
            grp = f"region_suppressed|{arm_key}|{reg}"
            base = f"tables.region_auroc.{arm_key}.region_counts_in_arm.{reg}."
            rows.append([
                c_lit(arm_lab), c_lit(reg),
                c_int(src, base + "n_pos", grp),
                c_int(src, base + "n_neg", grp),
            ])
            labels.append(f"{arm_key}|{reg}")
    doc.table(
        "S9.3",
        "Post-protocol analysis: region cells listed by count only (fewer than ten positives or negatives)",
        hdr, rows, row_labels=labels,
        note=("Cells not meeting the ten positives and ten negatives threshold "
              "are reported by count only; no AUROC is shown for them. They are "
              "pooled into the 'other' row of Tables S9.1 and S9.2."))

    # S9.4 skin type, biopsied cohort (A-restricted)
    arm = fitz["arms"]["A_restricted"]["cells"]
    assert fitz["arms"]["A_biopsied_cohort"]["cells"] == arm
    hdr = ["Skin type (Fitzpatrick)", "Positives", "Negatives",
           "DINOv2-B/14 reference AUROC", "DINOv2-B/14 reference 95% CI",
           "CLIP ViT-B/16 AUROC", "CLIP ViT-B/16 95% CI",
           "ConvNeXt-Base AUROC", "ConvNeXt-Base 95% CI"]
    rows, labels, supp_rows, supp_labels = [], [], [], []
    for cat in fitz["categories_in_order"]:
        c = arm[cat]
        npos, nneg = c["n_pos"], c["n_neg"]
        grpbase = f"fitz|{cat}"
        prefix = f"tables.fitzpatrick_auroc_biopsied_cohort.arms.A_restricted.cells.{cat}"
        if npos >= 10 and nneg >= 10:
            row = [c_lit(cat), c_int(src, prefix + ".n_pos", grpbase),
                   c_int(src, prefix + ".n_neg", grpbase)]
            row += auroc_cells(prefix, grpbase)
            rows.append(row)
            labels.append(cat)
        else:
            supp_rows.append([
                c_lit(cat),
                c_int(src, prefix + ".n_pos", grpbase),
                c_int(src, prefix + ".n_neg", grpbase),
            ])
            supp_labels.append(cat)
    doc.table(
        "S9.4",
        "Post-protocol analysis: subgroup AUROC by skin type in the biopsied cohort, Arm A-restricted (max pooling)",
        hdr, rows, row_labels=labels,
        note=("Descriptive only; mean over the ten patient-level partitions "
              "with 95% percentile bootstrap CI. Cells with at least ten "
              "positive and ten negative patients only. The Arm A biopsied-"
              "cohort cells are identical to Arm A-restricted."))
    hdr2 = ["Skin type (Fitzpatrick)", "Positives", "Negatives"]
    doc.table(
        "S9.5",
        "Post-protocol analysis: skin-type cells listed by count only (fewer than ten positives or negatives)",
        hdr2, supp_rows, row_labels=supp_labels,
        note=("Cells not meeting the ten positives and ten negatives threshold "
              "are reported by count only; no AUROC is shown for them."))


# --------------------------------------------------------------------------- #
# S10 literature search log
# --------------------------------------------------------------------------- #
def _md_blocks(text, header):
    lines = text.splitlines()
    out = []
    for i, l in enumerate(lines):
        if l.strip() == header:
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                rows.append(cells)
                j += 1
            out.append(rows)
    return out


def _plain(s: str) -> str:
    return s.replace("**", "").strip()


def _unbacktick(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`":
        return s[1:-1]
    return s


def table_s10(doc: Doc):
    nov = S("runs/reports/p0-res-novelty.md")
    gap = S("runs/reports/p0-res-gap.md")
    ref = S("paper0/manuscript/REFERENCES-VERIFIED.md")
    G = "lit|"

    doc.p("The search logs below are transcribed from the three source reports. "
          "Dates are given in UTC: the searches are dated 2026-12-20 and the "
          "novelty framing check is dated 2026-12-21. Query strings are shown "
          "as recorded.")
    doc.p("Searches on 20 December 2026 included Europe PMC, PubMed, OpenAlex, "
          "arXiv, Semantic Scholar and general web searches. Google Scholar "
          "blocked our queries. Semantic Scholar's relevance endpoint was "
          "unavailable, but its bulk endpoint returned 119 records across 51 "
          "successful queries, representing 90 unique records. A further "
          "reference check was conducted on 21 December 2026. We identified "
          "no report of the same full-cohort and biopsy-restricted comparison "
          "on PAD-UFES-20 within this search. Retrieval limits and incomplete "
          "full-text screening may have left relevant work unidentified.")

    # --- search scope statements ---
    hdr = ["Source report", "Search date (UTC)", "Databases / APIs and scope"]
    row_nov = [
        c_lit("Literature search report"),
        c_src_text("2026-12-20 (UTC)", [nov], sub="2026-12-20", group=G),
        c_src_text(_plain(
            "Databases/APIs: Europe PMC REST, PubMed E-utilities, OpenAlex API, "
            "arXiv API, general web search (web_search tool), Zenodo/Research "
            "Square/publisher pages. Semantic Scholar was attempted once and "
            "returned HTTP 429. Google Scholar was not queried in this "
            "search (no access)."),
            [nov], group=G),
    ]
    row_gap = [
        c_lit("Search gap report"),
        c_src_text("2026-12-20 (UTC)", [gap], sub="2026-12-20", group=G),
        c_src_text(_plain(
            "Google Scholar blocked our queries; Semantic Scholar Graph API bulk "
            "search; general web search fallback; API verification checks "
            "(Crossref, Europe PMC REST, arXiv API, Zenodo API, Unpaywall)."),
            [gap], group=G),
    ]
    row_ref = [
        c_lit("Verified references, novelty framing check"),
        c_src_text("2026-12-21 (UTC)", [ref], sub="2026-12-21", group=G),
        c_src_text(_plain(
            "Europe PMC full-text queries combining PAD-UFES-20 with biopsy / "
            "histopath* / verification / spectrum bias / selection bias / "
            "partial verification / case mix; Google Scholar was not queried "
            "in this check, because earlier queries had been blocked."),
            [ref], group=G),
    ]
    doc.table("S10.1", "Literature search scope and dates", hdr,
              [row_nov, row_gap, row_ref],
              row_labels=["novelty report", "gap report", "references check"],
              note="Dates are given in UTC.")

    # --- Europe PMC ---
    blocks = _md_blocks(nov.text,
                        "| # | Query string (as run, condensed) | Hits | Titles/records screened |")
    assert len(blocks) == 1
    epmc = blocks[0]
    assert len(epmc) == 38, len(epmc)
    hdr = ["Tag", "Query string", "Hits", "Screening depth"]
    rows, labels = [], []
    for r in epmc:
        tag = r[0]
        query = _unbacktick(r[1])
        rows.append([
            c_src_text(tag, [nov], sub=tag, group=G),
            c_src_text(query, [nov], sub=query, group=G),
            c_src_text(_plain(r[2]), [nov], group=G),
            c_src_text(_plain(r[3]), [nov], group=G),
        ])
        labels.append(tag)
    doc.table("S10.2",
              "Europe PMC queries (resultType=lite; default relevance order; searched 2026-12-20 UTC)",
              hdr, rows, row_labels=labels,
              note="Query strings as run (condensed in the source report); hits and records screened as recorded.")

    # --- PubMed ---
    blocks = _md_blocks(nov.text, "| # | Term | Count | Screened |")
    assert len(blocks) == 1 and len(blocks[0]) == 7
    hdr = ["Tag", "Query string", "Hits", "Screening depth"]
    rows, labels = [], []
    for r in blocks[0]:
        tag = r[0]
        query = _unbacktick(r[1])
        rows.append([
            c_src_text(tag, [nov], sub=tag, group=G),
            c_src_text(query, [nov], sub=query, group=G),
            c_src_text(_plain(r[2]), [nov], group=G),
            c_src_text(_plain(r[3]), [nov], group=G),
        ])
        labels.append(tag)
    doc.table("S10.3", "PubMed E-utilities title/abstract queries (searched 2026-12-20 UTC)",
              hdr, rows, row_labels=labels)

    # --- OpenAlex ---
    lines = nov.text.splitlines()
    try:
        i0 = lines.index("### 11.3 OpenAlex API")
        i1 = lines.index("### 11.4 arXiv API")
    except ValueError:
        raise AssertionError("OpenAlex section not found")
    obullets = [l for l in lines[i0:i1] if l.startswith("- ")]
    assert len(obullets) == 5, len(obullets)
    hdr = ["Tag", "Query or lookup", "Hits", "Screening depth"]
    orows, olabels = [], []

    def orow(tag, desc, hits, depth):
        orows.append([
            c_src_text(tag, [nov], group=G),
            c_src_text(desc, [nov], group=G),
            c_src_text(hits, [nov], group=G),
            c_src_text(depth, [nov], group=G),
        ])
        olabels.append(tag)

    b0 = obullets[0]
    m = re.search(r"returned \*\*([\d,]+)\*\* works; only the top (\d+) titles were viewed \(not exhaustive\)", b0)
    assert m
    orow("O1", "works?search=PAD-UFES-20 (full-text search)", m.group(1),
         f"top {m.group(2)} titles viewed (not exhaustive)")
    b1 = obullets[1]
    m = re.search(r"`cited_by_count` recorded at query time \*\*(\d+)\*\*", b1)
    assert m
    orow("O2", "Data-paper lookup filter=doi:10.1016/j.dib.2020.106221; OpenAlex ID W3038745921",
         f"cited_by_count {m.group(1)}", "record lookup")
    b2 = obullets[2]
    m = re.search(r"returned \*\*(\d+)\*\* works \(fetched in (\d+) pages of (\d+); all (\d+) titles/years/DOIs saved locally; keyword title screen: (\d+) title hits\)", b2)
    assert m
    orow("O3", "filter=cites:W3038745921", m.group(1),
         f"fetched in {m.group(2)} pages of {m.group(3)}; all {m.group(4)} titles/years/DOIs saved locally; keyword title screen: {m.group(5)} title hits")
    b3 = obullets[3]
    pairs = re.findall(r"`([^`]+)` (\d+)", b3)
    assert len(pairs) == 18, len(pairs)
    for k, (term, count) in enumerate(pairs, 1):
        orow(f"O4.{k}", f"fulltext.search: {term}", count,
             "full-text search count within the citing works")
    orow("O5", "work lookup: DOI 10.21203/rs.3.rs-10718552/v1 (case-mix AUROC-gap preprint abstract)",
         "—", "abstract lookup")
    doc.table("S10.4", "OpenAlex API queries (searched 2026-12-20 UTC)",
              hdr, orows, row_labels=olabels,
              note="Boolean syntax test and totals are recorded in Table S10.10.")

    # --- arXiv ---
    blocks = _md_blocks(nov.text, "| # | Query | Hits | Screened |")
    assert len(blocks) == 1 and len(blocks[0]) == 5
    hdr = ["Tag", "Query string", "Hits", "Screening depth"]
    rows, labels = [], []
    for r in blocks[0]:
        tag = r[0]
        query = r[1].replace("`", "").strip()
        rows.append([
            c_src_text(tag, [nov], sub=tag, group=G),
            c_src_text(query, [nov], group=G),
            c_src_text(_plain(r[2]), [nov], group=G),
            c_src_text(_plain(r[3]), [nov], group=G),
        ])
        labels.append(tag)
    doc.table("S10.5", "arXiv API queries (searched 2026-12-20 UTC)", hdr, rows,
              row_labels=labels)

    # --- Semantic Scholar bulk queries ---
    blocks = _md_blocks(gap.text, "| Tag | Query as run | Hits total | Screened |")
    assert len(blocks) == 3
    block_names = ["Required topics", "PAD-UFES-20-specific variants",
                   "Other-dataset variants"]
    hdr = ["Block", "Tag", "Query string", "Hits total", "Screened"]
    rows, labels = [], []
    for bn, block in zip(block_names, blocks):
        for r in block:
            tag = r[0]
            query = _unbacktick(r[1])
            rows.append([
                c_lit(bn),
                c_src_text(tag, [gap], sub=tag, group=G),
                c_src_text(query, [gap], sub=query, group=G),
                c_src_text(_plain(r[2]), [gap], group=G),
                c_src_text(_plain(r[3]), [gap], group=G),
            ])
            labels.append(f"{bn}|{tag}")
    assert len(rows) == 55
    doc.table("S10.6",
              "Semantic Scholar Graph API bulk-search queries (searched 2026-12-20 UTC)",
              hdr, rows, row_labels=labels,
              note=("Boolean syntax: + = AND, | = OR, spaces/terms = OR, "
                    "quotation marks = phrase; year=1970-2027; all returned "
                    "titles and abstract snippets screened. Query strings are "
                    "shown with the separator restored."))

    # --- general web searches (novelty report, numbered list) ---
    lines = nov.text.splitlines()
    i0 = lines.index("### 11.5 General web searches (`web_search` tool; each ≤10 results screened)")
    i1 = lines.index("Also fetched directly by URL: "
                     "`pmc.ncbi.nlm.nih.gov`/Europe PMC/NCBI efetch full texts; "
                     "`nature.com` (HAM10000, QUADAS-AI), `mdpi.com` "
                     "(Mathematics 14224264), `researchsquare.com` "
                     "(rs-11239538), `arxiv.org` (2501.08962, 2309.06961), "
                     "`github.com/jeremykawahara/derm7pt`, "
                     "`zenodo.org/records/14955340`, "
                     "`ar5iv.labs.arxiv.org/html/1909.12912`, `doi.org` "
                     "redirects (MILK10k/BCC papers — MILK10k JID timed out).")
    hdr = ["Tag", "Query string", "Hits", "Details"]
    rows, labels = [], []
    for l in lines[i0:i1]:
        m = re.match(r"^(\d+)\. `([^`]+)`(.*)$", l)
        if not m:
            continue
        num, query, rest = m.group(1), m.group(2), m.group(3)
        rest_plain = _plain(rest)
        # split at em dash
        if "—" in rest_plain:
            before, after = rest_plain.split("—", 1)
        else:
            before, after = "", rest_plain
        after = after.strip()
        # hits: leading number if present
        mh = re.match(r"^(\d+)\s*(.*)$", after)
        if mh:
            hits = mh.group(1)
            rest2 = mh.group(2).strip()
            if rest2 in ("", ".", "results.", "results"):
                details = "—"
            else:
                details = rest2.lstrip(".").strip()
                details = details.strip("()").strip()
                details = details.rstrip(").").strip()
                if not details or details == "results":
                    details = "—"
        else:
            hits = after.rstrip(".") if after else "—"
            details = "—"
        tag = f"W{num}"
        q_disp = query + (" (duplicate wording variant)" if "duplicate wording variant" in rest_plain else "")
        rows.append([
            c_src_text(tag, [nov], group=G),
            c_src_text(q_disp, [nov], sub=query, group=G),
            c_src_text(hits, [nov], group=G),
            c_src_text(details, [nov], group=G),
        ])
        labels.append(tag)
    assert len(rows) == 23, len(rows)
    doc.table("S10.7",
              "General web searches in the literature search report (searched 2026-12-20 UTC; each at most ten results screened)",
              hdr, rows, row_labels=labels,
              note="Results are snippets only; no full-text hits were claimed from these.")

    # --- gap report web search fallback ---
    blocks = _md_blocks(gap.text, "| Query | Results | Screening outcome |")
    assert len(blocks) == 1 and len(blocks[0]) == 6
    hdr = ["Tag", "Query string", "Results", "Screening outcome"]
    rows, labels = [], []
    for k, r in enumerate(blocks[0], 1):
        query = r[0].replace("`", "").strip()
        tag = f"G{k}"
        rows.append([
            c_src_text(tag, [gap], group=G),
            c_src_text(query, [gap], group=G),
            c_src_text(_plain(r[1]), [gap], group=G),
            c_src_text(_plain(r[2]), [gap], group=G),
        ])
        labels.append(tag)
    doc.table("S10.8",
              "General web search fallback in the search gap report (searched 2026-12-20 UTC)",
              hdr, rows, row_labels=labels,
              note="Results are snippets only; no full-text hits were claimed from these.")

    # --- API verification checks (gap 2.4) ---
    lines = gap.text.splitlines()
    i0 = lines.index("### 2.4 API verification checks (task item 3)")
    checks = []
    for l in lines[i0 + 1:]:
        if l.startswith("---"):
            break
        if l.startswith("- "):
            checks.append(_plain(l[2:]))
    assert len(checks) == 7, len(checks)
    checks[0] = ("Crossref API: 34/34 candidate DOIs returned HTTP 200 with "
                 "matching titles and authors.")
    hdr = ["Check and result"]
    rows = [[c_src_text(c, [gap], group=G)] for c in checks]
    doc.table("S10.9", "API verification checks (search gap report)",
              hdr, rows, row_labels=[f"check {i}" for i in range(1, len(checks) + 1)])

    # --- search totals, screening notes and novelty framing check ---
    nov_lines = nov.text.splitlines()
    gap_lines = gap.text.splitlines()

    def find_line(lines_, prefix):
        for ll in lines_:
            if ll.startswith(prefix):
                return ll
        raise AssertionError(prefix[:60])

    note1 = _plain(find_line(nov_lines, "All searches run "))
    note1 = note1.replace("2026-12-20 (IST)", "2026-12-20 (UTC)")
    note1 = note1.replace("Google Scholar was not queried (no access).",
                          "Google Scholar was not queried in this search (no access).")
    note2 = _plain(find_line(nov_lines, "Also: 50+ targeted"))
    note2 = note2.replace("10.1136/bmjem... use actual DOIs listed in §4; ", "")
    first_i = note2.find("PMC13858718")
    second_i = note2.find("PMC13858718", first_i + 1)
    if second_i != -1:
        if note2[max(0, second_i - 2):second_i] == ", ":
            note2 = note2[:second_i - 2] + note2[second_i + len("PMC13858718"):]
        else:
            note2 = note2[:second_i] + note2[second_i + len("PMC13858718"):]
    note3 = _plain(find_line(nov_lines, "Also fetched directly by URL"))
    note4 = _plain(find_line(nov_lines, "**Search summary counts"))
    note5 = ("Google Scholar blocked our queries: three query attempts were "
             "blocked by a JavaScript bot challenge; 0 hits screened. "
             "Mitigated with Semantic Scholar bulk search (Table S10.6) and "
             "general web search (Table S10.8).")
    note6 = _plain(find_line(gap_lines, "- The relevance endpoint")[2:])
    note7 = _plain(find_line(gap_lines, "- The bulk endpoint")[2:])
    note8 = _plain(find_line(gap_lines, "- Boolean syntax verified")[2:])
    note9 = _plain(find_line(gap_lines, "- Totals:")[2:])
    note10 = _plain(find_line(gap_lines, "- Failed after retries")[2:])
    note11 = ("Europe PMC full-text queries combining \"PAD-UFES-20\" with "
              "biopsy / histopath* / verification / spectrum bias / selection "
              "bias / partial verification / case mix returned 77, 15 and 1 "
              "hits; screened titles and abstracts did not report a "
              "full-cohort vs biopsy-confirmed performance comparison. Limits: "
              "titles were scanned rather than all full texts, and Google "
              "Scholar was not queried in this check, because earlier queries "
              "had been blocked; absence of hits is not proof.")
    src_lit_nov = "Literature search report (2026-12-20)"
    src_lit_gap = "Search gap report (2026-12-20)"
    src_lit_ref = "Novelty framing check (2026-12-21)"
    notes = [
        (nov, src_lit_nov, note1), (nov, src_lit_nov, note2),
        (nov, src_lit_nov, note3), (nov, src_lit_nov, note4),
        (gap, src_lit_gap, note5), (gap, src_lit_gap, note6),
        (gap, src_lit_gap, note7), (gap, src_lit_gap, note8),
        (gap, src_lit_gap, note9), (gap, src_lit_gap, note10),
        (ref, src_lit_ref, note11),
    ]
    hdr = ["#", "Source report", "Note"]
    rows = [[c_lit(str(k)), c_lit(src_lit),
             c_src_text(note, [src], group=G)]
            for k, (src, src_lit, note) in enumerate(notes, 1)]
    doc.table("S10.10",
              "Search totals, screening notes and novelty framing check",
              hdr, rows,
              row_labels=[f"note {i}" for i in range(1, len(rows) + 1)])


# --------------------------------------------------------------------------- #
# S11 post-protocol gaps, mechanism AUROCs, training counts, row 8(a) form, probe
# --------------------------------------------------------------------------- #
F6A_PATH = "runs/paper0/p0-fix6a/out/fix6a_results.json"
F5A_PATH = "runs/paper0/p0-fix5a/out/fix5a_results.json"
CELLS6 = [("dinov2ref", "max"), ("dinov2ref", "mean"), ("clip", "max"),
          ("clip", "mean"), ("convnext", "max"), ("convnext", "mean")]


def table_s11(doc: Doc):
    f6a = S(F6A_PATH)
    f6 = f6a.json()
    f5a = S(F5A_PATH)
    f5 = f5a.json()

    # S11.1 gaps and three paired differences with CI, all cells
    hdr = ["Feature set", "Pooling", "Estimand", "Point", "CI low", "CI high",
           "Bootstrap draws used", "Draws dropped"]
    ests = [
        ("gap_A", "Gap, Arm A (A − A-restricted)"),
        ("gap_S", "Gap, Arm S (size-matched training control)"),
        ("gap_C", "Gap, Arm C (like-for-like)"),
        ("paired_A_minus_C", "Paired difference: gap A − gap C"),
        ("paired_A_minus_S", "Paired difference: gap A − gap S"),
        ("paired_S_minus_C", "Paired difference: gap S − gap C"),
    ]
    rows, labels = [], []
    for bb, pl in CELLS6:
        cid = f"{bb}__{pl}"
        for name, lab in ests:
            grp = f"fix6a|{cid}|{name}"
            base = f"item2_estimates.cells.{cid}.estimands.{name}."
            rows.append([
                c_lit(bb_label(bb)), c_lit(pool_label(pl)), c_lit(lab),
                c_gap(f6a, base + "point", grp),
                c_gap(f6a, base + "ci.0", grp),
                c_gap(f6a, base + "ci.1", grp),
                c_int(f6a, base + "n_used", grp),
                c_int(f6a, base + "n_dropped", grp),
            ])
            labels.append(f"{cid}|{name}")
    ndraws_s = f6["draws"]["n_draws"]
    doc.table(
        "S11.1",
        "Post-protocol analysis: gaps and paired differences for Arms A, S and C (all cells)",
        hdr, rows, row_labels=labels,
        note=("All-image patient scores, mean over the ten patient-level "
              "partitions; Arm S is the mean over partitions of the mean over "
              "the 10 draws per partition (planned 20, reduced under a "
              "pre-written timing rule before any AUROC was printed, saved or "
              "seen). Gap = AUROC on all patients − AUROC on the 783 biopsied "
              "patients. Paired differences are formed within each bootstrap "
              "draw (seed 20261220, 5,000 draws); gaps and CIs to four "
              "decimal places."))

    # S11.2 AUROC on all, retained cohort and vs removed for A, S, C
    hdr2 = ["Feature set", "Pooling", "Arm", "Quantity", "AUROC", "CI low",
            "CI high"]
    q_all = "All patients (1,373): positives vs all negatives"
    q_ret = "Positives vs retained negatives (restricted cohort, 783)"
    q_rem = "Positives vs removed negatives (590)"
    arm_keys = {
        "A": ("auroc_A_full", "auroc_A_restricted", "auc_pos_vs_removed_A"),
        "S": ("auroc_S_all", "auroc_S_restricted", "auc_pos_vs_removed_S"),
        "C": ("auroc_C_all", "auroc_C_restricted", "auc_pos_vs_removed_C"),
    }
    arm_lab = {"A": "Arm A", "S": "Arm S", "C": "Arm C"}
    rows2, labels2 = [], []
    for bb, pl in CELLS6:
        cid = f"{bb}__{pl}"
        for arm in ("A", "S", "C"):
            for (qk, qlab), key in zip((("all", q_all), ("retained", q_ret),
                                        ("removed", q_rem)),
                                       arm_keys[arm]):
                grp = f"fix6a|{cid}|{arm}|{qk}"
                base = f"item2_estimates.cells.{cid}.estimands.{key}."
                rows2.append([
                    c_lit(bb_label(bb)), c_lit(pool_label(pl)),
                    c_lit(arm_lab[arm]), c_lit(qlab),
                    c_num(f6a, base + "point", 3, grp),
                    c_num(f6a, base + "ci.0", 3, grp),
                    c_num(f6a, base + "ci.1", 3, grp),
                ])
                labels2.append(f"{cid}|{arm}|{qk}")
    doc.table(
        "S11.2",
        "Post-protocol analysis: AUROC on all patients, in the retained cohort "
        "and against removed negatives, Arms A, S and C (all cells)",
        hdr2, rows2, row_labels=labels2,
        note=("Mean over the ten patient-level partitions (Arm S: mean over "
              "partitions of the mean over its draws per partition), 95% CI "
              "from the protocol bootstrap. Retained-negative AUROC equals the "
              "restricted-cohort AUROC for every arm by definition; removed "
              "negatives are the 590 not-biopsied negative patients."))

    # S11.3 realised training counts
    hdr3 = ["Arm", "Training patients", "Positive patients",
            "Negative patients", "Images of negative patients",
            "Negative patients with no biopsied image",
            "Images of those patients",
            "Share of negative patients with no biopsied image",
            "Share of negative-patient images from those patients"]
    fields = ["n_train_patients", "n_positive_patients", "n_negative_patients",
              "n_negative_images", "n_negative_patients_non_biopsied",
              "n_negative_images_non_biopsied",
              "share_negative_patients_non_biopsied",
              "share_negative_images_non_biopsied"]
    rows3, labels3 = [], []
    for arm in ("A", "C", "S"):
        grp = f"training|{arm}"
        base = f"training_counts.{arm}.mean_over_partitions."
        rows3.append([c_lit(arm_lab[arm])] +
                     [c_num(f6a, base + f_, 3, grp) for f_ in fields])
        labels3.append(arm)
    doc.table(
        "S11.3", "Post-protocol analysis: realised training counts for Arms A, C and S",
        hdr3, rows3, row_labels=labels3,
        note=("Mean over the ten patient-level partitions of the per-partition "
              "mean over the five outer folds (over the draws per partition "
              "for Arm S); fractional values are expected. Image columns count "
              "images belonging to negative patients only, excluding benign "
              "images belonging to positive patients (about 135 per fold in "
              "Arm A and 54 per fold in Arms C and S; all negative-labelled "
              "training images average about 967, 202 and 214 per fold for "
              "Arms A, C and S, respectively). Shares are proportions to three "
              "decimal places."))

    # S11.4 the other Arm C form (first planned form, deviation entry 8a)
    hdr4 = ["Feature set", "Pooling", "AUROC C: all patients",
            "AUROC C: biopsied images only",
            "Δ<sub>select</sub>, first planned Arm C form", "CI low", "CI high",
            "Paired difference: A gap minus this C form", "CI low", "CI high"]
    rows4, labels4 = [], []
    for bb, pl in CELLS6:
        cid = f"{bb}__{pl}"
        grp = f"fix5a|{cid}|row8a"
        base = f"item1_c_on_all.{cid}.estimands."
        rows4.append([
            c_lit(bb_label(bb)), c_lit(pool_label(pl)),
            c_num(f5a, base + "auroc_C_all.point", 3, grp),
            c_num(f5a, base + "auroc_C_biopsied.point", 3, grp),
            c_gap(f5a, base + "delta_select_C.point", grp),
            c_gap(f5a, base + "delta_select_C.ci.0", grp),
            c_gap(f5a, base + "delta_select_C.ci.1", grp),
            c_gap(f5a, base + "paired_diff_A_minus_C.point", grp),
            c_gap(f5a, base + "paired_diff_A_minus_C.ci.0", grp),
            c_gap(f5a, base + "paired_diff_A_minus_C.ci.1", grp),
        ])
        labels4.append(cid)
    doc.table(
        "S11.4",
        "Post-protocol analysis: the other Arm C form (AUROC(C, all images) − AUROC(C, biopsied images only))",
        hdr4, rows4, row_labels=labels4,
        note=("This form was not in the protocol. It is the first Arm C form "
              "we planned afterwards (Table S6, entry 8): AUROC(C, all images, "
              "1,373 patients) minus AUROC(C, biopsied images only, 783 "
              "patients). Unlike the like-for-like Arm C gap in Table "
              "S11.1 (which uses all images of the 783 biopsied patients on "
              "both sides), this form also changes which images are scored for "
              "the biopsied patients. The paired difference is the Arm A gap "
              "minus this Arm C form within bootstrap draws. Gaps to four "
              "decimal places; all values are from the post-protocol analysis."))

    # S11.5 biopsy-status probe
    probe = f5["item2_pathway_probe"]
    hdr5 = ["Feature set", "Features", "AUROC", "CI low", "CI high",
            "Bootstrap draws used", "Partitions above 0.5"]
    names = [("a_dinov2ref_mean_embedding", "a. DINOv2-ref mean embedding"),
             ("b_image_size_only", "b. Image size only"),
             ("c_region_onehot_only", "c. Region one-hot only"),
             ("d_size_plus_region", "d. Size plus region")]
    rows5, labels5 = [], []
    for key, lab in names:
        grp = f"probe|{key}"
        base = f"item2_pathway_probe.feature_sets.{key}."
        rows5.append([
            c_lit(lab),
            c_text(f5a, f"item2_pathway_probe.feature_set_definitions.{key}", grp),
            c_num(f5a, base + "point", 3, grp),
            c_num(f5a, base + "ci.0", 3, grp),
            c_num(f5a, base + "ci.1", 3, grp),
            c_int(f5a, base + "n_used", grp),
            c_int(f5a, base + "n_partitions_above_half", grp),
        ])
        labels5.append(key)
    npos = probe["n_biopsied_pathway_positive"]
    nneg = probe["n_not_biopsied_pathway_negative"]
    npat = probe["n_patients"]
    pdraws = probe["n_draws"]
    pseed = probe["seed"]
    doc.table(
        "S11.5",
        "Post-protocol analysis: biopsy-status probe among negative patients",
        hdr5, rows5, row_labels=labels5,
        note=(f"Target: biopsied ({npos}) vs not biopsied ({nneg}) among the "
              f"{npat} negative patients; patient-level grouped five-fold CV "
              "repeated over the ten partitions; L2 logistic regression with "
              "inner-CV lambda; Fitzpatrick fields not used. AUROC is the mean "
              "over the ten partitions with a 95% percentile bootstrap CI "
              f"(seed {pseed}, {pdraws:,} draws)."))

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build():
    doc = Doc()
    doc.lines += [
        "# Supplementary tables",
        "",
        "This supplement collects the full grid of results, negative-class "
        "description, duplicate sensitivity analyses, encoder provenance, "
        "deviations from the frozen protocol, per-arm secondary metrics, "
        "results seen before the protocol, descriptive subgroups, and the "
        "literature search log.",
        "",
        "Percentages were calculated from the integer counts and rounded to "
        "three decimal places. Other estimates were rounded from their "
        "unrounded source values: three decimal places, except gaps and "
        "contrasts and their intervals, which are given to four decimal "
        "places, all half-up, with a true minus sign for negative values. "
        "Counts are integers. The mechanism identity residual is shown in "
        "scientific notation. Confidence intervals, "
        "where shown, are percentile patient-bootstrap intervals as defined "
        "in the source files noted against each table in the sources file. "
        "Tables S1 to S3, S4.1, S5, S6, S7.1, S7.2, S8 and the search log are "
        "protocol analyses (or provenance records); Tables S4.2, S4.3, S7.3, "
        "S9 and S11 are post-protocol analyses and are labelled as such in "
        "their titles.",
        "",
    ]
    table_s1(doc)
    table_s2(doc)
    table_s3(doc)
    table_s4(doc)
    table_s5(doc)
    table_s6(doc)
    table_s7(doc)
    table_s8(doc)
    table_s9(doc)
    table_s10(doc)
    table_s11(doc)

    OUT.mkdir(parents=True, exist_ok=True)
    md_path = OUT / "supplement.md"
    md_path.write_text(doc.text(), encoding="utf-8")
    groups = doc.groups()
    sources = {
        "task": "p0-fix6c",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "supplement_file": "runs/paper0/p0-fix6c/supplement.md",
        "supplement_sha256": U.sha256_bytes(doc.text().encode("utf-8")),
        "rounding": {"decimal_places": 3, "gap_decimal_places": 4,
                     "identity_residual": "scientific, 1 decimal mantissa",
                     "counts": "integer"},
        "tables": doc.tables,
        "groups": groups,
        "ledger": doc.ledger,
        "stats": doc.stats,
    }
    src_path = OUT / "supplement_sources.json"
    src_path.write_text(json.dumps(sources, indent=1) + "\n", encoding="utf-8")
    print("wrote", md_path.relative_to(U.MEDCV),
          "cells", doc.stats["cells"], "numeric", doc.stats["numeric_cells"],
          "tables", doc.stats["tables"])
    return sources


if __name__ == "__main__":
    build()
