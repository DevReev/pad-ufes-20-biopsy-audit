#!/usr/bin/env python3
"""build_supplement_v9.py -- Paper 0 p0-r1d supplement v9 (stage 2).

supplement_v9.md = the current supplement of `runs/paper0/p0-fix6c/` with
rows 16 and 17 of the deviations record added to Table S6 (title updated to
"Deviations 1 to 21"), plus the ISIC 2020 replication tables (S12.1 to
S12.8c) built from aggregate JSON / markdown sources only. No internal
paths, ids or worker names; British spelling; provenance stamps live in the
JSON only.

CLI:
  python3 scripts/paper0/p0-r1d/build_supplement_v9.py \
      [--results PATH] [--cohort PATH] [--outdir DIR]
Defaults are the stage-2 real input and output locations.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402

ARM_NAME = {"A": "Arm A", "S": "Arm S", "Simg": "Arm S-img", "C": "Arm C"}
INTERNAL_PATTERNS = [
    (r"\bp0-[a-z0-9-]+\b", "[task]"),
    (r"\bcx-\d+[a-z0-9-]*\b", "[task]"),
    (r"\bfix\d+[a-z]?\b", "[task]"),
    (r"\brob-t\d+\b", "[task]"),
    (r"\bscripts/[\w./-]+", "[path]"),
    (r"\bruns/[\w./-]+", "[path]"),
    (r"\bworker\b", "agent"),
]


def sanitize(text: str) -> str:
    """Remove internal task identifiers, paths and worker names."""
    out = text
    for pat, rep in INTERNAL_PATTERNS:
        out = re.sub(pat, rep, out, flags=re.I)
    return out


def parse_screen_table(text: str):
    """Parse the first markdown table in the screening note."""
    lines = text.splitlines()
    block = []
    started = False
    for line in lines:
        if line.startswith("|"):
            started = True
            block.append(line)
        elif started:
            break
    if not block:
        raise ValueError("no screening table found")
    headers = [c.strip() for c in
               re.split(r"(?<!\\)\|", block[0].strip()[1:-1])]
    rows = []
    for b in block[2:]:
        cells = re.split(r"(?<!\\)\|", b.strip()[1:-1])
        rows.append([c.strip().replace("\\|", "|") for c in cells])
    return headers, rows


def deviations_rows(deviations_text: str,
                    wanted=(16, 17, 18, 19, 20, 21)):
    """Return the markdown table rows (numbers wanted) from the deviations
    record, sanitised."""
    rows = {}
    for line in deviations_text.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|", line)
        if m and int(m.group(1)) in wanted:
            rows[int(m.group(1))] = sanitize(line.strip())
    missing = [n for n in wanted if n not in rows]
    if missing:
        raise ValueError(f"deviations rows missing: {missing}")
    return [rows[n] for n in wanted]


def modify_base(base_text: str, deviations_text: str):
    """Add rows 16 to 21 to Table S6 of the base supplement."""
    old_head = "### Table S6. Deviations 1 to 15 from the frozen protocol"
    new_head = "### Table S6. Deviations 1 to 21 from the frozen protocol"
    assert old_head in base_text
    text = base_text.replace(old_head, new_head, 1)
    lines = text.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if line.startswith("| 15 | 2026-12-29T10:42:09Z |"):
            idx = i
            break
    if idx is None:
        raise ValueError("Table S6 row 15 not found in base supplement")
    new_rows = deviations_rows(deviations_text)
    lines = lines[:idx + 1] + new_rows + lines[idx + 1:]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else ""), new_rows


def table_s12_1(doc, src: U.Source):
    headers = ["Encoder", "Pooling", "Estimand", "Point", "CI low", "CI high"]
    estimands = [
        ("gap_A", "Gap, Arm A"),
        ("gap_S", "Gap, Arm S"),
        ("gap_Simg", "Gap, Arm S-img"),
        ("gap_C", "Gap, Arm C"),
        ("gap_Simg_minus_C", "Paired difference: gap S-img − gap C"),
        ("gap_A_minus_C", "Paired difference: gap A − gap C"),
        ("gap_A_minus_S", "Paired difference: gap A − gap S"),
        ("gap_S_minus_C", "Paired difference: gap S − gap C"),
        ("gap_A_minus_Simg", "Paired difference: gap A − gap S-img"),
        ("delta_images",
         "Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B)"),
        ("delta_train",
         "Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images "
         "only)"),
    ]
    data = src.json()
    b = data["bootstrap"]
    ndraws = data["n_draws"]
    nboot = U.bootstrap_draws(data)
    note = ("All-image patient scores, mean over the ten patient-level "
            "partitions; Arm S and Arm S-img are the mean over partitions of "
            "the mean over the draws per partition. Gap = AUROC on all "
            "patients − AUROC on the biopsied patients (patients with at "
            "least one biopsied image). Paired differences and training "
            f"contrasts are formed within bootstrap draws (seed {b['seed']}, "
            f"{nboot} draws); gaps and intervals to four decimal places. "
            f"Draws per partition: {ndraws}.")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        for est, label in estimands:
            base = f"cells.{cid}.{est}"
            rows.append([
                U.c_lit(bb), U.c_lit(pl), U.c_lit(label),
                U.c_num(src, base + ".point", nd=4),
                U.c_num(src, base + ".ci_lo", nd=4),
                U.c_num(src, base + ".ci_hi", nd=4),
            ])
            row_labels.append(f"{cid}:{est}")
    doc.table("S12.1",
              "ISIC 2020 replication: gaps, paired differences and training "
              "contrasts",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_2(doc, src: U.Source):
    headers = ["Encoder", "Pooling", "Arm", "Quantity", "AUROC", "CI low",
               "CI high"]
    data = src.json()
    counts = data["counts"]
    ndraws = data["n_draws"]
    n_removed = counts["n_removed_negatives"]
    note = ("Mean over the ten patient-level partitions (Arm S and Arm "
            "S-img: mean over partitions of the mean over the draws per "
            f"partition, {ndraws} draws per partition), 95% confidence "
            "interval from the patient bootstrap. Retained negatives: "
            "negative patients with at least one biopsied image; removed "
            "negatives: negative patients with none "
            f"({n_removed} patients). Arms B and Arm C (biopsied images "
            "only) score the biopsied images only of the biopsied patients "
            "(patients with at least one biopsied image).")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        for arm in ("A", "S", "Simg", "C"):
            for est, q in (
                    (f"auc_all_{arm}",
                     "All patients: positives vs all negatives"),
                    (f"auc_retained_{arm}",
                     "Positives vs retained negatives"),
                    (f"auc_removed_{arm}",
                     "Positives vs removed negatives")):
                base = f"cells.{cid}.{est}"
                rows.append([
                    U.c_lit(bb), U.c_lit(pl), U.c_lit(ARM_NAME[arm]),
                    U.c_lit(q),
                    U.c_num(src, base + ".point", nd=3),
                    U.c_num(src, base + ".ci_lo", nd=3),
                    U.c_num(src, base + ".ci_hi", nd=3),
                ])
                row_labels.append(f"{cid}:{est}")
        for est, arm, q in (
                ("auc_B", "Arm B",
                 "Positives vs retained negatives, biopsied images only "
                 "(Arm A models)"),
                ("auc_Cbio", "Arm C, biopsied images only",
                 "Positives vs retained negatives, biopsied images only "
                 "(Arm C models)")):
            base = f"cells.{cid}.{est}"
            rows.append([
                U.c_lit(bb), U.c_lit(pl), U.c_lit(arm), U.c_lit(q),
                U.c_num(src, base + ".point", nd=3),
                U.c_num(src, base + ".ci_lo", nd=3),
                U.c_num(src, base + ".ci_hi", nd=3),
            ])
            row_labels.append(f"{cid}:{est}")
    doc.table("S12.2",
              "ISIC 2020 replication: AUROC on all patients, against "
              "retained negatives and against removed negatives, and on the "
              "biopsied images of biopsied patients",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_3(doc, src: U.Source):
    headers = ["Encoder", "Pooling", "Estimand", "Point", "CI low", "CI high"]
    note = ("Same-source analysis: AUROC computed over positive-negative "
            "patient pairs from the same source only, all pairs pooled. "
            "AUROCs to three decimal places; same-source gaps and their "
            "intervals to four decimal places.")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        for arm in ("A", "S", "Simg", "C"):
            arm_label = ARM_NAME[arm]
            for est, label, nd in (
                    (f"src_auc_all_{arm}",
                     "Same-source AUROC, all patients: positives vs all "
                     f"negatives, {arm_label}", 3),
                    (f"src_auc_retained_{arm}",
                     "Same-source AUROC: positives vs retained negatives, "
                     f"{arm_label}", 3),
                    (f"src_gap_{arm}", f"Same-source gap, {arm_label}", 4)):
                base = f"cells.{cid}.{est}"
                rows.append([
                    U.c_lit(bb), U.c_lit(pl), U.c_lit(label),
                    U.c_num(src, base + ".point", nd=nd),
                    U.c_num(src, base + ".ci_lo", nd=nd),
                    U.c_num(src, base + ".ci_hi", nd=nd),
                ])
                row_labels.append(f"{cid}:{est}")
        est = "src_gap_Simg_minus_C"
        base = f"cells.{cid}.{est}"
        rows.append([
            U.c_lit(bb), U.c_lit(pl),
            U.c_lit("Paired difference: same-source gap S-img − gap C"),
            U.c_num(src, base + ".point", nd=4),
            U.c_num(src, base + ".ci_lo", nd=4),
            U.c_num(src, base + ".ci_hi", nd=4),
        ])
        row_labels.append(f"{cid}:{est}")
    doc.table("S12.3",
              "ISIC 2020 replication: same-source analysis",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_4a(doc, src: U.Source):
    headers = ["Quantity", "AUROC"]
    note = ("Bag size: AUROC of the number of images per patient alone, on "
            "all patients and by negative group, to three decimal places.")
    rows = []
    row_labels = []
    for key, label in (("auc_all", "Images per patient alone, all patients"),
                       ("auc_removed",
                        "Images per patient alone, removed negatives"),
                       ("auc_retained",
                        "Images per patient alone, retained negatives")):
        base = f"bag_size.{key}"
        rows.append([U.c_lit(label), U.c_num(src, base, nd=3)])
        row_labels.append(f"bag_size:{key}")
    doc.table("S12.4a", "ISIC 2020 replication: bag size",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_4b(doc, src: U.Source):
    headers = ["Group", "Patients", "Images", "Mean", "Median", "Minimum",
               "Maximum"]
    note = ("Images per patient by group: patients and images are integers; "
            "mean to three decimal places, median to one decimal place, "
            "minimum and maximum integers.")
    rows = []
    row_labels = []
    for grp, label in (("positive", "Positive"),
                       ("retained_negative", "Retained negative"),
                       ("removed_negative", "Removed negative"),
                       ("all_patients", "All patients")):
        base = f"bag_size.images_per_patient_by_group.{grp}."
        rows.append([
            U.c_lit(label),
            U.c_int(src, base + "n_patients"),
            U.c_int(src, base + "total_images"),
            U.c_num(src, base + "mean", nd=3),
            U.c_num(src, base + "median", nd=1),
            U.c_int(src, base + "min"),
            U.c_int(src, base + "max"),
        ])
        row_labels.append(f"images_per_patient:{grp}")
    doc.table("S12.4b", "ISIC 2020 replication: images per patient by group",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_5a(doc, src: U.Source):
    headers = ["Arm", "Training patients", "Negative patients",
               "Images from negative patients",
               "Share of negative patients not biopsied"]
    note = ("Realised training counts: means over the ten patient-level "
            "partitions; fractional values are expected. Shares are "
            "proportions to three decimal places; a patient not biopsied has "
            "no biopsied image.")
    rows = []
    row_labels = []
    for arm in ("A", "C", "S", "Simg"):
        base = f"training_counts.arms.{arm}."
        rows.append([
            U.c_lit(ARM_NAME[arm]),
            U.c_num(src, base + "n_patients", nd=3),
            U.c_num(src, base + "n_negative_patients", nd=3),
            U.c_num(src, base + "n_negative_images", nd=3),
            U.c_num(src, base + "share_not_biopsied", nd=3),
        ])
        row_labels.append(f"training_counts:{arm}")
    doc.table("S12.5a", "ISIC 2020 replication: training counts by arm",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_5b(doc, src: U.Source):
    headers = ["Encoder and pooling", "Sensitivity",
               "Specificity, all negatives",
               "Specificity, retained negatives", "Mean cut-off"]
    note = ("Each patient's score was compared with the Arm A cut-off "
            "estimated for that patient's outer fold and model combination. "
            "Sensitivity and specificity were calculated within each "
            "partition and averaged over partitions. The last column is the "
            "mean of the fold-specific cut-offs.")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        base = f"fixed_cutoff.{cid}."
        rows.append([
            U.c_lit(f"{bb}, {pl}"),
            U.c_num(src, base + "sensitivity", nd=3),
            U.c_num(src, base + "specificity_all", nd=3),
            U.c_num(src, base + "specificity_retained", nd=3),
            U.c_num(src, base + "mean_cutoff", nd=3),
        ])
        row_labels.append(f"fixed_cutoff:{cid}")
    doc.table("S12.5b", "ISIC 2020 replication: fixed-cut-off operating "
              "points", headers, rows, note=note, row_labels=row_labels)


def table_s12_6(doc, screen: U.Source):
    text = screen.text
    headers, rows = parse_screen_table(text)
    note = ("All 63 public ISIC Archive collections were screened by "
            "aggregate counts from the archive API; web searches covered "
            "other sources and were not systematic. Counts are as recorded "
            "in the screening note of 2026-12-29 (UTC). Decision text is "
            "quoted unchanged.")
    row_specs = []
    for r in rows:
        row_specs.append([U.c_src_text(cell, screen) for cell in r])
    doc.table("S12.6", "ISIC 2020 replication: dataset screening",
              headers, row_specs, note=note,
              row_labels=[r[0] for r in rows])


def _short_to_raw(r1f: U.Source) -> dict:
    """Short hospital name -> raw archive attribution string."""
    src = r1f.json()["sources"]
    return {short: v["raw_source"] for short, v in src.items()}


def _raw_to_short(r1f: U.Source) -> dict:
    inv = {raw: short for short, raw in _short_to_raw(r1f).items()}
    return inv


def table_s12_7(doc, cohort: U.Source, r1f: U.Source):
    headers = ["Source", "Patients", "Images", "Positive patients",
               "Retained negative patients", "Removed negative patients",
               "Images of positive patients",
               "Images of retained negative patients",
               "Images of removed negative patients"]
    note = ("Patients and images by source (short source names), from the "
            "archive attribution field. Retained negatives are negative "
            "patients with at least one biopsied image; removed negatives "
            "are negative patients with none. Counts are integers.")
    s2r = _short_to_raw(r1f)
    cohort_sources = set(cohort.json()["counts"]["source"]["patient_counts"])
    unmapped = cohort_sources - set(s2r.values())
    if unmapped:
        raise ValueError(f"cohort sources without a short name: {unmapped}")
    rows = []
    row_labels = []
    for short in sorted(s2r):
        raw = s2r[short]
        label = U.c_label(r1f, f"sources.{short}.raw_source", display=short)
        rows.append([
            label,
            U.c_int(cohort, f"counts.source.patient_counts.{raw}"),
            U.c_int(cohort, f"counts.source.image_counts.{raw}"),
            U.c_int(cohort, f"counts.source.by_group.{raw}.positive"),
            U.c_int(cohort,
                    f"counts.source.by_group.{raw}.retained_negative"),
            U.c_int(cohort,
                    f"counts.source.by_group.{raw}.removed_negative"),
            U.c_int(
                cohort,
                "counts.groups.by_group.positive.source_image_counts."
                f"{raw}"),
            U.c_int(
                cohort,
                "counts.groups.by_group.retained_negative.source_image_counts."
                f"{raw}"),
            U.c_int(
                cohort,
                "counts.groups.by_group.removed_negative.source_image_counts."
                f"{raw}"),
        ])
        row_labels.append(short)
    doc.table("S12.7",
              "ISIC 2020 replication: patients and images by source",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_8a(doc, src: U.Source):
    headers = ["Encoder", "Pooling", "Estimand", "Point", "CI low", "CI high"]
    data = src.json()
    bands = U.band_list(data)
    note = ("Same image-count band: AUROC over positive-negative patient "
            "pairs in which both patients fall in the same band of total "
            f"images ({', '.join(bands)}), all pairs pooled; the same for "
            "pairs matched on both band and source. AUROCs to three decimal "
            "places; gaps and their intervals to four decimal places. "
            "Bootstrap draws with no eligible pair are dropped and counted.")
    rows = []
    row_labels = []
    matchings = (
        ("cnt_", "Same image-count band", "same image-count band"),
        ("cntsrc_", "Same image-count band and source",
         "same image-count band and source"),
    )
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        for prefix, mlabel, plabel in matchings:
            for arm in ("A", "S", "Simg", "C"):
                al = ARM_NAME[arm]
                for suffix, label, nd in (
                        (f"auc_all_{arm}",
                         f"{mlabel}: AUROC all patients, positives vs all "
                         f"negatives, {al}", 3),
                        (f"auc_retained_{arm}",
                         f"{mlabel}: AUROC positives vs retained negatives, "
                         f"{al}", 3),
                        (f"gap_{arm}", f"{mlabel}: gap, {al}", 4)):
                    est = prefix + suffix
                    base = f"cells.{cid}.{est}"
                    rows.append([
                        U.c_lit(bb), U.c_lit(pl), U.c_lit(label),
                        U.c_num(src, base + ".point", nd=nd),
                        U.c_num(src, base + ".ci_lo", nd=nd),
                        U.c_num(src, base + ".ci_hi", nd=nd),
                    ])
                    row_labels.append(f"{cid}:{est}")
            est = f"{prefix}gap_Simg_minus_C"
            base = f"cells.{cid}.{est}"
            rows.append([
                U.c_lit(bb), U.c_lit(pl),
                U.c_lit(f"Paired difference: {plabel} gap S-img − gap C"),
                U.c_num(src, base + ".point", nd=4),
                U.c_num(src, base + ".ci_lo", nd=4),
                U.c_num(src, base + ".ci_hi", nd=4),
            ])
            row_labels.append(f"{cid}:{est}")
    doc.table("S12.8a",
              "ISIC 2020 replication: same image-count band and "
              "band-and-source analyses",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_8b(doc, src: U.Source):
    headers = ["Image-count band", "Positive", "Retained negative",
               "Removed negative"]
    note = ("Patients by band of total images and group. Image count is the "
            "number of all images of the patient in the final cohort; "
            "counts are integers.")
    rows = []
    row_labels = []
    for band in U.band_list(src.json()):
        row = [U.c_lit(band)]
        for g in ("positive", "retained_negative", "removed_negative"):
            row.append(U.c_int(
                src, f"counts.count_bands.by_band_group.{band}.{g}"))
        rows.append(row)
        row_labels.append(band)
    doc.table("S12.8b",
              "ISIC 2020 replication: patients by image-count band and "
              "group", headers, rows, note=note, row_labels=row_labels)


def table_s12_8c(doc, src: U.Source, r1f: U.Source):
    headers = ["Image-count band", "Source", "Positive",
               "Retained negative", "Removed negative"]
    note = ("Patients by image-count band, source (short source names) and "
            "group; counts are integers.")
    data = src.json()
    cb = data["counts"]["count_bands"]["by_band_source_group"]
    r2s = _raw_to_short(r1f)
    rows = []
    row_labels = []
    unknown = set()
    for band in U.band_list(data):
        present = list(cb.get(band, {}))
        for raw in present:
            if raw not in r2s:
                unknown.add(raw)
        for raw in sorted(present, key=lambda r: r2s.get(r, r)):
            short = r2s[raw]
            base = f"counts.count_bands.by_band_source_group.{band}.{raw}."
            row = [U.c_lit(band),
                   U.c_label(r1f, f"sources.{short}.raw_source",
                             display=short)]
            for g in ("positive", "retained_negative", "removed_negative"):
                row.append(U.c_int(src, base + g))
            rows.append(row)
            row_labels.append(f"{band}:{short}")
    if unknown:
        raise ValueError(f"band source names without a short name: {unknown}")
    doc.table("S12.8c",
              "ISIC 2020 replication: patients by image-count band, source "
              "and group", headers, rows, note=note, row_labels=row_labels)


def table_s12_9a(doc, r1f: U.Source):
    headers = ["Source", "Encoder", "Pooling", "Arm A", "Arm S",
               "Arm S-img", "Arm C", "S-img minus C"]
    note = ("Gaps within each source: positives and negatives restricted "
            "to patients from the same source; mean over the ten "
            "patient-level partitions (Arm S and Arm S-img: mean over the "
            "draws per partition), with 95% confidence intervals in "
            "parentheses (low to high), rounded half-up from full precision "
            "to three decimal places. Gap = AUROC on all patients minus "
            "AUROC on the biopsied patients (patients with at least one "
            "biopsied image); Arm A: trained on everyone; Arm S: same "
            "number of negative patients as C, drawn from everyone; Arm "
            "S-img: as S, also approximately matched on images from "
            "negative patients; Arm C: trained on biopsied images only. "
            "Bootstrap draws with no positive or retained-negative patient "
            "weight in a source are skipped and counted in Table S12.9b.")
    rows = []
    row_labels = []
    for short in sorted(r1f.json()["sources"]):
        label = U.c_label(r1f, f"sources.{short}.raw_source", display=short)
        for cid in U.CELLS:
            bb, pl = U.cell_label(cid)
            row = [label, U.c_lit(bb), U.c_lit(pl)]
            for est in ("gap_A", "gap_S", "gap_Simg", "gap_C",
                        "gap_Simg_minus_C"):
                base = f"sources.{short}.cells.{cid}.{est}"
                row.append(U.c_triple(r1f, base + ".point",
                                      base + ".ci_lo",
                                      base + ".ci_hi", nd=3))
            rows.append(row)
            row_labels.append(f"{short}:{cid}")
    doc.table("S12.9a",
              "ISIC 2020 replication: gaps within each contributing source "
              "(added after the results were seen)",
              headers, rows, note=note, row_labels=row_labels)


def table_s12_9b(doc, r1f: U.Source):
    headers = ["Source", "Positive", "Retained negative",
               "Removed negative",
               "Share of same-source pairs, full cohort",
               "Share of same-source pairs, biopsied cohort",
               "Skipped bootstrap draws"]
    note = ("Patients by source and group; retained negatives are negative "
            "patients with at least one biopsied image and removed negatives "
            "are negative patients with none. For each cohort, a source's "
            "pair share is its number of positive-negative patient pairs "
            "divided by the sum of those pair counts across the five "
            "sources. Shares are given to three decimal places. Skipped "
            "bootstrap draws are those with no positive or no "
            "retained-negative patient weight for that source.")
    rows = []
    row_labels = []
    for short in sorted(r1f.json()["sources"]):
        base = f"sources.{short}."
        rows.append([
            U.c_label(r1f, f"sources.{short}.raw_source", display=short),
            U.c_int(r1f, base + "patient_counts.positive"),
            U.c_int(r1f, base + "patient_counts.retained_negative"),
            U.c_int(r1f, base + "patient_counts.removed_negative"),
            U.c_num(r1f, base + "pair_share.full", nd=3),
            U.c_num(r1f, base + "pair_share.retained", nd=3),
            U.c_int(r1f, base + "bootstrap.n_skipped"),
        ])
        row_labels.append(short)
    doc.table("S12.9b",
              "ISIC 2020 replication: gaps within each contributing source "
              "(added after the results were seen): patients, same-source "
              "pair shares and skipped draws",
              headers, rows, note=note, row_labels=row_labels)


def _c_penalty_mode(src: U.Source, base: str, group=None) -> dict:
    """Most frequent penalty in a distribution object: the key with the
    highest count, ties broken by the smaller penalty."""
    dist = U.jget(src.json(), base + ".distribution")
    key = sorted(dist.items(), key=lambda kv: (-kv[1], float(kv[0])))[0][0]
    return {"display": key, "kind": "mode", "nd": None,
            "sources": [{"file": src.relpath,
                         "key": base + ".distribution",
                         "sha256": src.sha256, "value": dist,
                         "group": group}]}


def table_s12_10(doc, pen: U.Source):
    headers = ["Encoder", "Pooling", "Arm", "Fits",
               "Fits at the smallest penalty",
               "Fits at the largest penalty",
               "Most frequent penalty",
               "Partitions (or partition-draw pairs) in which folds chose "
               "more than one penalty"]
    data = pen.json()
    grid = data["checks"]["penalty_grid"]
    note = ("Fits are the outer-fold fits recorded in the saved shards: 50 "
            "for Arms A and C and 500 for Arms S and S-img. The mixed-penalty "
            "column counts the partitions (out of 10) for Arms A and C and "
            "the partition-draw pairs (out of 100) for Arms S and S-img in "
            "which the folds chose more than one penalty. No fit chose the "
            "smallest or the largest penalty. Primary cell (DINOv2, "
            "maximum), gaps to three decimal places: Arm A 0.073 in 7 "
            "single-penalty partitions and 0.074 in 3 mixed-penalty "
            "partitions; Arm C −0.076 in 1 single-penalty partition and "
            "−0.062 in 9 mixed-penalty partitions.")
    arm_order = ("A", "S", "Simg", "C")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_parts(cid)
        for arm in arm_order:
            base = f"penalties.{bb}.{pl}.{arm}"
            node = U.jget(data, base)
            mixed_key = ("partition_draw_pairs_with_more_than_one_penalty"
                         if "partition_draw_pairs_with_more_than_one_penalty"
                         in node else
                         "partitions_with_more_than_one_penalty")
            rows.append([
                U.c_lit(U.BB_NAME[bb]), U.c_lit(U.POOL_LABEL[pl]),
                U.c_lit(ARM_NAME[arm]),
                U.c_int(pen, base + ".n_fits"),
                U.c_int(pen, base + ".smallest_count"),
                U.c_int(pen, base + ".largest_count"),
                _c_penalty_mode(pen, base),
                U.c_int(pen, base + "." + mixed_key),
            ])
            row_labels.append(f"{cid}:{arm}")
    doc.table("S12.10",
              "ISIC 2020 replication: chosen penalties",
              headers, rows, note=note, row_labels=row_labels)
    assert grid  # penalty grid present in the source file


def build(results_rel: str, outdir: Path, cohort_rel: str = U.COHORT_COUNTS,
          deviations_rel: str = U.DEVIATIONS,
          r1f_rel: str = U.R1F_BY_SOURCE,
          r1g_rel: str = U.R1G_PENALTIES):
    src = U.S(results_rel)
    cohort = U.S(cohort_rel)
    deviations = U.S(deviations_rel)
    r1f = U.S(r1f_rel)
    r1g = U.S(r1g_rel)
    data = src.json()
    synthetic = bool(data.get("synthetic", False))
    screen = U.S(U.SCREEN_SOURCE)
    base = U.S(U.BASE_SUPPLEMENT)
    modified_base, added_dev_rows = modify_base(base.text, deviations.text)

    doc = U.TableDoc()
    doc.title("ISIC 2020 replication", level=2)
    if synthetic:
        doc.p(f"**{U.SYNTH_BANNER}.** Stage 1 build on synthetic values in "
              "the analysis schema; no table in this section is a result.")
    doc.p("Tables S12.1 to S12.10 report the ISIC 2020 replication of the "
          "selection and training-dependence analyses. Arm A: trained on "
          "everyone; Arm S: same number of negative patients as Arm C, drawn "
          "from everyone; Arm S-img: as S, also approximately matched on "
          "images from negative patients; Arm C: trained on biopsied images "
          "only. Each patient was assigned the most frequent attribution of "
          "their images in the archive; a source can cover more than one "
          "clinic. A biopsied "
          "patient is a patient with at least one biopsied image; retained "
          "negatives are negative patients with at least one biopsied image "
          "and removed negatives are negative patients with none. Estimates "
          "are means over the ten patient-level partitions unless stated "
          f"otherwise; draws per partition: {data['n_draws']}. Confidence "
          "intervals, where shown, are percentile patient-bootstrap "
          f"intervals (seed {data['bootstrap']['seed']}, "
          f"{U.bootstrap_draws(data)} draws). Rounding follows the policy at "
          "the head of this supplement: estimates to three decimal places "
          "except gaps and contrasts and their intervals, to four decimal "
          "places, half-up, with a true minus sign for negative values.")
    table_s12_1(doc, src)
    table_s12_2(doc, src)
    table_s12_3(doc, src)
    table_s12_4a(doc, src)
    table_s12_4b(doc, src)
    table_s12_5a(doc, src)
    table_s12_5b(doc, src)
    table_s12_6(doc, screen)
    table_s12_7(doc, cohort, r1f)
    table_s12_8a(doc, src)
    table_s12_8b(doc, src)
    table_s12_8c(doc, src, r1f)
    table_s12_9a(doc, r1f)
    table_s12_9b(doc, r1f)
    table_s12_10(doc, r1g)

    added = doc.text()
    full = modified_base + ("\n" if not modified_base.endswith("\n") else "") \
        + added
    assert full.startswith(modified_base)
    outdir.mkdir(parents=True, exist_ok=True)
    md_path = outdir / "supplement_v9.md"
    md_path.write_text(full, encoding="utf-8")
    sources = {
        "task": "p0-r1d",
        "stage": "stage2",
        "generated_utc": U.now_utc(),
        "synthetic": synthetic,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "base_supplement_file": U.BASE_SUPPLEMENT,
        "base_supplement_sha256": base.sha256,
        "deviations_file": deviations_rel,
        "deviations_sha256": deviations.sha256,
        "deviations_rows_added": [16, 17, 18, 19, 20, 21],
        "modified_base_sha256": U.sha256_bytes(modified_base.encode("utf-8")),
        "added_section_sha256": U.sha256_bytes(added.encode("utf-8")),
        "supplement_file": U.rel(md_path),
        "supplement_sha256": U.sha256_bytes(full.encode("utf-8")),
        "results_file": results_rel,
        "results_sha256": src.sha256,
        "cohort_file": cohort_rel,
        "cohort_sha256": cohort.sha256,
        "by_source_file": r1f_rel,
        "by_source_sha256": r1f.sha256,
        "penalties_file": r1g_rel,
        "penalties_sha256": r1g.sha256,
        "screen_file": U.SCREEN_SOURCE,
        "screen_sha256": screen.sha256,
        "rounding": {"decimal_places": 3, "gap_decimal_places": 4,
                     "mean_images_per_patient": 3,
                     "median_images_per_patient": 1},
        "tables": doc.tables,
        "groups": doc.groups(),
        "ledger": doc.ledger,
        "stats": doc.stats,
    }
    U.write_json(outdir / "supplement_v9_sources.json", sources)
    print("wrote", U.rel(md_path), "cells", doc.stats["cells"],
          "numeric", doc.stats["numeric_cells"], "tables",
          doc.stats["tables"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=U.REAL_RESULTS)
    ap.add_argument("--cohort", default=U.COHORT_COUNTS)
    ap.add_argument("--r1f", default=U.R1F_BY_SOURCE)
    ap.add_argument("--r1g", default=U.R1G_PENALTIES)
    ap.add_argument("--outdir", default=str(U.OUT2_DIR))
    args = ap.parse_args()
    build(args.results, Path(args.outdir), args.cohort, r1f_rel=args.r1f,
          r1g_rel=args.r1g)


if __name__ == "__main__":
    main()
