# Paper 0 protocol and statistical analysis plan

**Version 1.0 — FINAL TEXT FOR REGISTRATION (2026-12-20).** Content identical to v0.4, which passed independent re-review (master-reviewer: FREEZE-READY); only this header and §9 changed. This text is frozen by writing its sha256 to `FREEZE.txt` (time recorded in `LOG.md`); after that every change goes to `DEVIATIONS.md`. Not externally registered at freeze (user decision 2026-12-20); if registered later, the registration post-dates the freeze and is reported as such. Earlier versions: `protocol-history/`.

Reporting guidelines followed: TRIPOD+AI (prediction model evaluation; checklist filled at write-up), STARD 2015 items on verification and reference standard, CLAIM 2024 where applicable.

## 1. Question

How much does restricting the evaluation cohort to biopsy-confirmed lesions change the reported patient-level discrimination of one fixed skin lesion classifier on smartphone images, and how much of that change comes from which patients are included versus which images are scored?

This is a **methods/evaluation** question about reported performance. It makes no diagnostic or clinical claim, no claim that biopsy *causes* the difference, and no claim about performance in routine care.

## 2. Data

- PAD-UFES-20 (Pacheco et al., Data in Brief 2020), Mendeley Data DOI 10.17632/zr7vgbcyr2.1, licence CC BY 4.0 (to be re-verified, `ETHICS.md` §2). Public, de-identified, smartphone images with clinical metadata collected under the source study's ethics approval.
- Data stays on Kaggle/Colab VMs (project rule). Only aggregate outputs come back.
- **Unit of analysis: patient.** All images of a patient stay in one fold.
- **Target (confirmed by audit, 2026-12-20):** image positive = `diagnostic` ∈ {BCC, SCC, MEL}; negative = {ACK, NEV, SEK}. Patient positive if any of its scored images is positive. Arm A labels include non-biopsied (clinically diagnosed) images — disclosed in the paper. Patient labels rebuilt from biopsied images for B/C: 0 changes; 0 disagreements between B and A-restricted.
- **Cohorts (reproduced exactly by independent code):** A 1,373 patients (643/730), 2,298 images; B = C = A-restricted 783 patients (643/140); 1,342 biopsied images; A-restricted 1,478 images. 110 patients mix malignant and benign images; 96 mix biopsied and non-biopsied.
- **Identifiers:** 250 `lesion_id` strings occur under more than one patient (1,641 unique strings, 1,891 patient–lesion pairs) → never group by `lesion_id` alone; grouping is by `patient_id`. 0 repeated `img_id`.
- **Duplicates:** exact (sha256) 15 pairs, all within one patient and fold. Near-duplicates (pHash, Hamming ≤ 8, threshold fixed before images were read): 26 groups / 68 images, of which 8 groups / 32 images cross patients and outer folds; 28 of 54 edges lie exactly at the threshold.
- **Provenance:** mirror `metadata.csv` sha256 equals the official file (14d14523…e9527). Image-level comparison with the official 3.59 GB archive is NOT yet done (audit hit its time cap); to be closed by ticket p0-audit-t10 before the freeze, else stated as a limitation.
- **Pre-protocol history to disclose:** B3 baseline timing discrepancy (`master-b3-phoneskin.md` item 2: JSON `frozen_utc` 18:10:00Z vs file mtime 18:00:40Z and mirror start 18:09:46Z; frozen file not edited, corrected in prose). Features: `clean_embed` used for all images (the 1,166 'degraded' entries are a separate perturbed copy not used here).

## 3. Model (fixed; not the object of study)

Frozen image embedding (DINOv2-B/14 primary; §4.2 robustness item 2 for the others) → L2-penalised logistic regression, specified exactly as in `scripts/sandbox/cx/cx10_b3_pooling.py` (sha256 `fa549ab9…32b1`): loss = mean log-loss + ½·λ·‖w‖², intercept unpenalised; no class weights; features z-scored per feature with mean/SD fitted on the training rows of each fit only (SD < 1e-8 → 1); no L2 normalisation of embeddings; solver L-BFGS-B, max_iter 500, gtol 1e-6, ftol 1e-12; λ grid 10^k for k = −6 … 4 (11 values), identical for all backbones. λ is chosen by stratified, patient-grouped inner CV (k = max(2, min(4, n_pos, n_neg)), seed 1) on training patients only, maximising inner patient-level AUROC; ties go to the smallest λ (first argmax). A λ at a grid edge is reported, never changed. Inner pooling equals outer pooling. Patient score = max (primary) or mean of that patient's image probabilities; patient label = 1 if any scored image is positive. AUROC is computed on pooled out-of-fold patient scores. Outer folds: 5, `int(sha256(salt+'|'+patient_id),16) % 5`.

## 4. Analyses

### 4.1 Seen before this protocol (reported as such, never as confirmatory)

From `runs/sandbox/cx-11/out/out/cx11_result.json` (sha256 `154bfafc…806e8`), one fold partition, bootstrap 2,000 draws seed 0:

| Arm | Description | n patients | AUROC (95% CI) |
|---|---|---:|---|
| A | train and evaluate on all images | 1,373 | 0.889 (0.872–0.905) |
| B | A's fits, evaluated on biopsied images only | 783 | 0.790 (0.749–0.830) |
| C | train and evaluate on biopsied images only | 783 | 0.783 (0.742–0.824) |
| A-restricted | A's fits, all images of B's patients | 783 | 0.780 (0.739–0.819) |

Paired: B−C +0.007 (−0.027 to +0.041); A-restricted−B −0.010 (−0.025 to −0.001). Also seen: the cx-10 pooling rerun and the original B3 baseline (`runs/reports/master-b3-phoneskin.md`).

### 4.2 Pre-specified (to be frozen before running) — DRAFT

**Primary analysis.** DINOv2-B/14, max pooling. Δ_select = AUROC(A, all 1,373 patients) − AUROC(A-restricted, the 783 biopsied-image patients), same fitted models, computed in each of the 10 partitions `p0-split-01…10`; the primary estimate is the mean over these 10. The `b3-fold` partition is seen and excluded from the primary (reported separately).

**CI.** Patient bootstrap, seed 20261220, 5,000 draws: each draw resamples the 1,373 patients once (with replacement), recomputes the pooled out-of-fold AUROC for the full and restricted sets (restricted = resampled patients belonging to the 783) under every partition, and averages over partitions. Draws lacking a class in either set are dropped and counted. 95% percentile interval. The CI is conditional on the fitted out-of-fold scores and does not include refit variability. DeLong is not used (nested, overlapping samples; cannot cover the split average).

**Mechanism identity (pre-specified).** All 643 positives are kept and 590 of the 730 negatives are removed, and A-restricted patient scores equal A's for those patients. Hence Δ_select = (590/730)·(AUC[positives vs removed negatives] − AUC[positives vs retained negatives]). Both AUCs are reported, and the removed-vs-retained contrast is reported by negative diagnosis (ACK/NEV/SEK). Δ_select measures negative case-mix (spectrum), not verification bias as such.

**Secondary estimands.**
- Δ_images = AUROC(A-restricted) − AUROC(B): same patients, which images are scored.
- Δ_train = AUROC(B) − AUROC(C): same evaluation set, training population changes.
- Decomposition of A − B into Δ_select + Δ_images.

**Robustness (each reported in full, no selection of the best):**
1. Split seeds: R = 10 alternative patient-level 5-fold partitions, fold = `int(sha256(salt+'|'+patient_id),16) % 5` with salts `p0-split-01` … `p0-split-10` (fixed 2026-12-20), plus the original cx-11 partition (`b3-fold`) reported separately as the seen one. Report the distribution of each Δ across splits.
2. Backbones (fixed 2026-12-20 before any result on them): (i) DINOv2-B/14 (primary, Apache-2.0); (ii) OpenAI CLIP ViT-B/16 image encoder (MIT licence; `openai/clip-vit-base-patch16`); (iii) ConvNeXt-Base ImageNet-22k→1k (`timm` `convnext_base.fb_in22k_ft_in1k`, Apache-2.0). Same preprocessing rule per encoder as its reference implementation, global pooled embedding, same logistic head and lambda grid. Exact revisions and weight sha256 recorded at freeze.
3. Pooling: max (primary) and mean patient pooling.
4. Negative-class composition: describe negatives kept/removed by biopsy restriction (diagnosis mix, age, Fitzpatrick, anatomical site, image count per patient, image size/device fields where present). Descriptive only.
5. Duplicates (two pre-specified sensitivity analyses): (a) group-aware folds — every near-duplicate group (pHash ≤ 8, audit definition) is forced into one outer fold together with all patients it touches (connected components of patient ∪ duplicate links); (b) duplicate-collapsed — keep one image per near-duplicate group (lowest img_id) and rerun. Both on all 3 backbones × partition `p0-split-01`. Group-aware fold = `int(sha256(salt+'|'+min patient_id in component),16) % 5`. In collapse, patients left with no images are dropped and labels recomputed; cohort counts reported. Sensitivity of the duplicate definition: repeat both at pHash thresholds 6 and 10.
6. Secondary metrics: sensitivity at specificity 0.90 — threshold = 10th percentile of negative patients' inner-CV out-of-fold scores among that outer fold's training patients, within the same arm; achieved specificity reported alongside. Calibration slope is primary for calibration; intercept descriptive only (log-odds prevalence shift ≈ 1.6 between cohorts). AUPRC reported with its prevalence baseline.

**Interpretation rule (fixed in advance).** The selection effect is called "material" only if the lower 95% bound of the primary Δ_select is ≥ 0.02 (fixed margin) *and* the sign is the same in ≥ 8/10 partitions *and* in all 3 backbones. The partitions reuse the same patients, so agreement across them shows stability, not independent evidence; they and the backbones are robustness analyses, not confirmatory. Otherwise the effect is reported as uncertain. Either outcome is written up.

**No selective reporting.** The full grid (3 backbones × 2 poolings × 11 partitions × all arms, plus duplicate analyses and secondary metrics) is a supplementary table and forest plot; no cell is omitted. The abstract quotes the primary only. Analysis code is hashed before the real-data run; any rerun or change goes to `DEVIATIONS.md`.

**Disclosed history.** The point value of Δ_select on `b3-fold` (≈ 0.109 = 0.889 − 0.780) is derivable from seen results, though its CI was never computed. Max pooling as primary was chosen after cx-10 (pooling comparison) was seen. Both are stated in the paper.

**Reporting items (TRIPOD+AI).** Precision: fixed available cohort, no sample-size calculation; precision shown by CI widths. Missing data: images/metadata missing or unreadable are counted and excluded, never imputed; counts reported. Subgroups (descriptive only, no inference): Fitzpatrick type and anatomical region where recorded. Limitations: single source, single dataset, Brazilian referral population. Code and data availability statements included.

## 5. Multiplicity

One primary estimand. Secondary and robustness results are descriptive; no p-value hunting; all are reported.

## 6. Compute and reproducibility

Kaggle or Colab CPU/GPU only; every session booked in `runs/sessions.jsonl`; code hash, config, seeds and output sha256 recorded per run; outputs aggregate-only.

## 7. Review

Headline numbers recomputed independently from raw per-patient scores on the VM by a reviewer who did not write the analysis code, before any number enters the manuscript.

## 8. What would change the plan

- Prior work already reports this exact comparison on PAD-UFES-20 → reframe as replication or change the question (decision recorded in `LOG.md`).
- Audit (2026-12-20): no patient leakage; independent recheck reproduced cx-11 bitwise (it shares algorithm, lambda grid and features, so it verifies the implementation, not the design). Cross-fold near-duplicates (8 groups) are handled by §4.2 item 5, not by changing the primary analysis.

## 9. Status at registration

- Prior-work check done (question open, to our knowledge, within the stated search; a further Google Scholar / Semantic Scholar search was still running at registration).
- Data and leakage audit done (§2). Image-level provenance of the data copy against the official archive was still running at registration (ticket p0-audit-t10); its result is reported either way, and if it cannot be confirmed it is stated as a limitation.
- Independent review: v0.3 FIX (8 changes) → v0.4 FREEZE-READY.
- Analysis code had not been run on real labels; feature extraction for the added backbones (no labels) may have started.
