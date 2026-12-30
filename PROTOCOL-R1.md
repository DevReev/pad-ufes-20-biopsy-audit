# Paper 0 replication protocol R1: ISIC 2020

Written by Claude Opus 5.6 (coordinator) on 2026-12-29 at the user's request, after all PAD-UFES-20 results were known and before any model of this study was scored on ISIC 2020. Locked by sha256 in `paper0/FREEZE-R1.txt`; not registered externally. Later changes go to `DEVIATIONS.md`. PROTOCOL.md v1.0 (P1) applies wherever this file is silent.

## Why ISIC 2020
Needed: patient ids, a per-image record of how the diagnosis was made, histology-confirmed cancers, and both biopsied and non-biopsied negatives. Aggregate counts from the ISIC Archive API (collection 70, 2026-12-29): 33,126 dermoscopic images, all with patient id; 584 malignant, all histopathology; 32,539 benign, of which 1,421 histopathology, 20,910 serial imaging, 10,208 expert consensus; 3 indeterminate. HAM10000 and BCN20000 have no patient ids in the archive. HIBA is reserved by the project.

**Known beforehand:** this project has used ISIC 2020 for other questions (exp2, cx-02), including classifier results on it. No comparison by biopsy status is known to the coordinator. This is a replication on public data the project has seen, not an untouched test set.

## Data
- Training set only. Challenge test set not used. Start from the approved plan of cx-02c (32,656 images, 2,040 patients): the 121 sealed ISIC 2024 patients stay excluded (assert overlap 0). Then collapse the official duplicate list, keeping one image per group by a label-blind hash.
- Positive image = official target malignant. Patient positive if any image is positive. The 3 indeterminate images follow the official target; report them.
- Biopsied = ISIC Archive `diagnosis_confirm_type` is histopathology, joined by image id. Missing values are counted and treated as not biopsied; a sensitivity analysis drops them if any exist.
- Source = the archive `attribution` field; a patient's source is their most frequent one.
- **Feasibility gate (counts only, before any score):** at least 200 positive, 100 retained negative and 100 removed negative patients, and every positive image biopsied. If it fails, stop and report the counts.

## Model and arms
Same three encoders, revisions, preprocessing, logistic model, penalty grid, inner CV, pooling and patient-level AUROC as P1. Ten partitions, same hash rule, salts `p0-r1-split-01` to `-10`. Arms A, A-restricted, B, C as P1; Arm C also scores all images.
- **Arm S** as DEVIATIONS row 9: Arm C's negative patients replaced by the same number drawn from all negative training patients, using all their images.
- **Arm S-img** (new): the same drawn patients, but each is randomly paired with one of the replaced patients and gives at most as many randomly chosen images as that patient had biopsied images. Needed because patients here have about 16 images each, so Arm S would have many more negative images than Arm C. If the realised image totals differ by more than 5%, say so.
- 10 draws, seed `sha256("p0-r1|<partition>|<fold>|<draw>")[:8]`. A timing gate may cut draws, for all cells at once and before any AUROC is seen, to no fewer than 3. Nothing else may be cut.

## Measures
1. **Primary:** gap of Arm A (Δ_select), DINOv2, maximum pooling, mean over ten partitions, P1 bootstrap (5,000 patient draws, seed 20261220).
2. **Key secondary:** gap S-img minus gap C.
3. Gaps of S, S-img and C; A minus C, S minus C, A minus S; Δ_images; Δ_train; AUROC of positives against removed and retained negatives, for every arm, encoder and pooling.
4. **Source check:** the Arm A, C and S-img gaps with AUROC computed only over positive-negative pairs from the same source (all pairs pooled), plus counts by source. If biopsy status follows source, the plain gap may reflect hospitals instead of patient selection.
5. **Bag size:** AUROC of the number of images per patient alone, on the full and restricted cohorts, and images per patient by group.
6. Sensitivity and specificity at Arm A's fixed cut-offs, as in the paper.

## Reading, fixed now
- **Selection gap replicates** if P1's material rule is met: lower limit of the primary at least 0.02, same sign in at least 8 of 10 partitions and in all three encoders.
- **Training dependence replicates** if the interval for S-img minus C is above 0 in the primary cell and the estimate is positive in all six cells.
- If a source-matched result loses its sign or its interval includes 0 where the plain one did not, the paper says the plain result may be due to source.
- Every outcome is reported in the abstract and text, including failure or a reversed sign. No encoder, pooling or arm is dropped. Nothing is pooled across the two datasets.
