#!/usr/bin/env python3
"""build_tables.py -- Paper 0 p0-r1d Tables 4 and 5 (ISIC 2020 replication).

table4.md: gaps in AUROC for Arms A, S, S-img and C, one row per cell,
  "x (lo to hi)", three decimals half-up, true minus signs.
table5.md: ONE table, at most 8 rows, columns Positive | Retained negative |
  Removed negative: patients, images, biopsied images, images per patient
  (mean, median), then patients by source.

CLI:
  python3 scripts/paper0/p0-r1d/build_tables.py \
      [--results PATH] [--outdir DIR]
Defaults are the stage-1 synthetic locations. The synthetic flag is read from
the results JSON (`synthetic` key) and adds the SYNTHETIC watermark.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402


def build_table4(src: U.Source, synthetic: bool):
    doc = U.TableDoc()
    doc.title("Table 4. ISIC 2020 replication: gaps in AUROC for Arms A, "
              "S, S-img and C")
    if synthetic:
        doc.p(U.synth_line(synthetic))
    doc.p("Gap = AUROC on all patients minus AUROC on the biopsied patients "
          "(patients with at least one biopsied image); Arm A: trained on "
          "everyone; Arm S: same number of negative patients as C, drawn "
          "from everyone; Arm S-img: as S, also matched on number of images; "
          "Arm C: trained on biopsied images only. S-img minus C and A minus "
          "C are paired differences; all values are means over the ten "
          "patient-level partitions, with 95% confidence intervals in "
          "parentheses (low to high), rounded half-up from full precision to "
          "three decimal places.")
    headers = ["Encoder and pooling", "Arm A", "Arm S", "Arm S-img", "Arm C",
               "S-img minus C", "A minus C"]
    cols = [("Arm A", "gap_A"), ("Arm S", "gap_S"), ("Arm S-img", "gap_Simg"),
            ("Arm C", "gap_C"), ("S-img minus C", "gap_Simg_minus_C"),
            ("A minus C", "gap_A_minus_C")]
    rows = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        row = [U.c_lit(f"{bb}, {pl}")]
        for _, est in cols:
            base = f"cells.{cid}.{est}"
            row.append(U.c_triple(src, base + ".point", base + ".ci_lo",
                                  base + ".ci_hi", nd=3))
        rows.append(row)
    doc.table("4", "ISIC 2020 replication: gaps in AUROC for Arms A, S, "
              "S-img and C", headers, rows, heading="")
    text = doc.text()
    sources = {
        "task": "p0-r1d",
        "table_file": "table4.md",
        "table_sha256": U.sha256_bytes(text.encode("utf-8")),
        "source_file": src.relpath,
        "source_sha256": src.sha256,
        "synthetic": synthetic,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "rounding": {"decimal_places": 3, "mode": "ROUND_HALF_UP",
                     "format": "<point> (<ci low> to <ci high>)"},
        "tables": doc.tables,
        "ledger": doc.ledger,
        "stats": doc.stats,
        "generated_utc": U.now_utc(),
    }
    return text, sources


def source_rows(data: dict):
    """Source names and group patient keys for the table 5 source rows.

    At most 3 source rows: keep the two largest sources by patient count and
    pool the rest as 'Other sources (n)'.
    """
    by_src = data["counts"]["by_source"]
    names = sorted(by_src, key=lambda k: (-by_src[k]["n_patients"], k))
    groups = ("positive", "retained_negative", "removed_negative")
    key_of = {"positive": "n_positive_patients",
              "retained_negative": "n_retained_negatives",
              "removed_negative": "n_removed_negatives"}
    rows = []
    if len(names) <= 3:
        for name in names:
            rows.append((name, {g: f"counts.by_source.{name}.{key_of[g]}"
                                for g in groups}))
    else:
        for name in names[:2]:
            rows.append((name, {g: f"counts.by_source.{name}.{key_of[g]}"
                                for g in groups}))
        rest = names[2:]
        rows.append((
            f"Other sources ({len(rest)})",
            {g: [f"counts.by_source.{n}.{key_of[g]}" for n in rest]
             for g in groups}))
    return rows


def build_table5(src: U.Source, cohort: U.Source, synthetic: bool):
    data = src.json()
    doc = U.TableDoc()
    doc.title("Table 5. ISIC 2020 replication: patients and images by "
              "group and by source")
    if synthetic:
        doc.p(U.synth_line(synthetic))
    doc.p("Counts are integers; images per patient are given to one decimal "
          "place. A biopsied patient is a patient with at least one biopsied "
          "image; retained negative: negative patients with at least one "
          "biopsied image; removed negative: negative patients with none.")
    headers = ["", "Positive", "Retained negative", "Removed negative"]
    grps = ("positive", "retained_negative", "removed_negative")
    counts_key = {"positive": "n_positive_patients",
                  "retained_negative": "n_retained_negatives",
                  "removed_negative": "n_removed_negatives"}
    rows = []
    row_labels = []
    # patients
    rows.append([U.c_lit("Patients")] +
                [U.c_int(src, f"counts.{counts_key[g]}") for g in grps])
    row_labels.append("Patients")
    # images
    rows.append([U.c_lit("Images")] + [
        U.c_int(src, f"bag_size.images_per_patient_by_group.{g}.total_images")
        for g in grps])
    row_labels.append("Images")
    # biopsied images
    rows.append([U.c_lit("Biopsied images")] + [
        U.c_int(cohort, f"counts.groups.by_group.{g}.biopsied_images")
        for g in grps])
    row_labels.append("Biopsied images")
    # images per patient mean, median
    rows.append([U.c_lit("Images per patient, mean")] + [
        U.c_num(src, f"bag_size.images_per_patient_by_group.{g}.mean", nd=1)
        for g in grps])
    row_labels.append("Images per patient, mean")
    rows.append([U.c_lit("Images per patient, median")] + [
        U.c_num(src, f"bag_size.images_per_patient_by_group.{g}.median", nd=1)
        for g in grps])
    row_labels.append("Images per patient, median")
    # patients by source
    for name, keymap in source_rows(data):
        row = [U.c_lit(name if name.startswith("Other sources")
                       else f"Patients, {name}")]
        for g in grps:
            k = keymap[g]
            if isinstance(k, list):
                vals = [U.jget(data, kk) for kk in k]
                iv = int(sum(vals))
                if iv != sum(vals):
                    raise ValueError("non-integer source patient sum")
                row.append({"display": U.fmt_int(iv), "kind": "sum",
                            "nd": None,
                            "sources": [{"file": src.relpath, "key": kk,
                                         "sha256": src.sha256,
                                         "value": U.jget(data, kk),
                                         "group": None} for kk in k]})
            else:
                row.append(U.c_int(src, k))
        rows.append(row)
        row_labels.append(name)
    if len(rows) > 8:
        raise ValueError(f"table 5 has {len(rows)} rows (max 8)")
    doc.table("5", "ISIC 2020 replication: patients and images by group "
              "and by source", headers, rows, row_labels=row_labels,
              heading="")
    text = doc.text()
    sources_json = {
        "task": "p0-r1d",
        "table_file": "table5.md",
        "table_sha256": U.sha256_bytes(text.encode("utf-8")),
        "source_file": src.relpath,
        "source_sha256": src.sha256,
        "cohort_file": cohort.relpath,
        "cohort_sha256": cohort.sha256,
        "synthetic": synthetic,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "tables": doc.tables,
        "ledger": doc.ledger,
        "stats": doc.stats,
        "generated_utc": U.now_utc(),
    }
    return text, sources_json


PRIMARY_CELL = "dinov2__max"
MATCHINGS = [
    ("Plain", ""),
    ("Same source", "src_"),
    ("Same image-count band", "cnt_"),
    ("Same source and image-count band", "cntsrc_"),
]


def build_table6(src: U.Source, synthetic: bool):
    """Main-text table 6: gaps for Arms A, S-img and C and the S-img minus C
    difference, for four matchings; the primary model in full, the other
    five only for Arm A and the S-img minus C difference."""
    doc = U.TableDoc()
    doc.title("Table 6. ISIC 2020 replication: gaps in AUROC with source and "
              "image-count matching")
    if synthetic:
        doc.p(U.synth_line(synthetic))
    doc.p("Gap = AUROC on all patients minus AUROC on the biopsied patients "
          "(patients with at least one biopsied image); Arm A: trained on "
          "everyone; Arm S-img: as S, also matched on number of images; "
          "Arm C: trained on biopsied images only. Same "
          "source: pairs of patients from the same source; same image-count "
          "band: pairs of patients in the same band of total images; both: "
          "same source and same band. Values are means over the ten "
          "patient-level partitions, with 95% confidence intervals in "
          "parentheses (low to high), rounded half-up to three decimal "
          "places; the primary model (DINOv2, maximum) is shown in full, "
          "and the other five encoder and pooling combinations for Arm A "
          "and the S-img minus C difference only.")
    headers = ["Encoder and pooling", "Matching", "Arm A", "Arm S-img",
               "Arm C", "S-img minus C"]
    dash = U.c_lit("–")
    rows = []
    row_labels = []
    for cid in U.CELLS:
        bb, pl = U.cell_label(cid)
        primary = cid == PRIMARY_CELL
        for label, prefix in MATCHINGS:
            row = [U.c_lit(f"{bb}, {pl}"), U.c_lit(label)]
            if primary:
                for suffix in ("gap_A", "gap_Simg", "gap_C",
                               "gap_Simg_minus_C"):
                    base = f"cells.{cid}.{prefix}{suffix}"
                    row.append(U.c_triple(src, base + ".point",
                                          base + ".ci_lo", base + ".ci_hi",
                                          nd=3))
            else:
                base = f"cells.{cid}.{prefix}gap_A"
                row.append(U.c_triple(src, base + ".point",
                                      base + ".ci_lo", base + ".ci_hi",
                                      nd=3))
                row.append(dash)
                row.append(dash)
                base = f"cells.{cid}.{prefix}gap_Simg_minus_C"
                row.append(U.c_triple(src, base + ".point",
                                      base + ".ci_lo", base + ".ci_hi",
                                      nd=3))
            rows.append(row)
            row_labels.append(f"{cid}:{label}")
    doc.table("6", "ISIC 2020 replication: gaps in AUROC with source and "
              "image-count matching", headers, rows,
              row_labels=row_labels, heading="")
    text = doc.text()
    sources = {
        "task": "p0-r1d",
        "table_file": "table6.md",
        "table_sha256": U.sha256_bytes(text.encode("utf-8")),
        "source_file": src.relpath,
        "source_sha256": src.sha256,
        "synthetic": synthetic,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "rounding": {"decimal_places": 3, "mode": "ROUND_HALF_UP",
                     "format": "<point> (<ci low> to <ci high>)"},
        "primary_cell": PRIMARY_CELL,
        "matchings": [m[0] for m in MATCHINGS],
        "tables": doc.tables,
        "ledger": doc.ledger,
        "stats": doc.stats,
        "generated_utc": U.now_utc(),
    }
    return text, sources


def build(results_rel: str, outdir: Path, cohort_rel: str = U.COHORT_COUNTS):
    src = U.S(results_rel)
    cohort = U.S(cohort_rel)
    synthetic = bool(src.json().get("synthetic", False))
    outdir.mkdir(parents=True, exist_ok=True)
    builders = [("table4", lambda: build_table4(src, synthetic)),
                ("table5", lambda: build_table5(src, cohort, synthetic)),
                ("table6", lambda: build_table6(src, synthetic))]
    for name, fn in builders:
        text, srcj = fn()
        (outdir / f"{name}.md").write_text(text, encoding="utf-8")
        srcj["table_file"] = U.rel(outdir / f"{name}.md")
        srcj["source_file"] = results_rel
        srcj["cohort_file"] = cohort_rel
        U.write_json(outdir / f"{name}_sources.json", srcj)
        print("wrote", U.rel(outdir / f"{name}.md"), "cells",
              srcj["stats"]["cells"], "rows", srcj["stats"]["rows"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=U.REAL_RESULTS)
    ap.add_argument("--cohort", default=U.COHORT_COUNTS)
    ap.add_argument("--outdir", default=str(U.OUT2_DIR))
    args = ap.parse_args()
    build(args.results, Path(args.outdir), args.cohort)


if __name__ == "__main__":
    main()
