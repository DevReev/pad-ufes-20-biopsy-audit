# Supplementary tables and figures

**Contents.** Table S1 (comprehensive PAD-UFES-20 grid and Δ<sub>train</sub>/Δ<sub>images</sub>) · Table S2 (mechanism by negative diagnosis) · Table S3 (negative-patient characteristics) · Table S4 (near-duplicate sensitivity analyses) · Table S5 (encoder provenance, software versions, unrechecked components) · Table S6 (protocol departures, entries 1–21) · Table S7 (per-arm AUROC, AUPRC, calibration, fixed cut-off) · Table S8 (pre-protocol observations) · Table S9 (descriptive subgroups: anatomical region, skin type) · Table S10 (literature search log, including 2026-12-30 update) · Table S11 (post-protocol Arms A, S, C and biopsy-status probe) · Table S12 (ISIC 2020 replication) · Supplementary Figures S1–S3 · Reporting Checklists (TRIPOD+AI, STARD 2015, CLAIM 2024).

This supplement documents the full results grid, the negative class, duplicate sensitivity analyses, encoder provenance, departures from the frozen protocol, secondary per-arm metrics, observations predating the protocol, descriptive subgroup findings, and the search log for the literature review.

Percentages derive from integer counts, to three decimal places. All remaining estimates were rounded from their unrounded source values: three decimal places as a rule, four for gaps, contrasts and their intervals, always half-up, and true minus signs mark negative values. Counts are integers. Scientific notation is used for the mechanism identity residual. Where displayed, confidence intervals are percentile patient-bootstrap intervals, as defined in the source files named against each table in the sources file. Protocol analyses (or provenance records) comprise Tables S1 to S3, S4.1, S5, S6, S7.1, S7.2, S8 and the search log; post-protocol analyses comprise Tables S4.2, S4.3, S7.3, S9 and S11, marked as such in their titles.

In Arm A, training and testing use everyone; Arm A-restricted tests Arm A on biopsied patients with all images; Arm B tests Arm A only on biopsied images of those patients; Arm C trains and tests on biopsied images only. In Tables S1, S4 and S7, Arm C is evaluated solely on biopsied images.

### Table S1.1. Comprehensive grid: arm AUROCs, gaps and residual of the mechanism identity

Eighty-eight configurations (4 feature sets x 2 poolings x 11 partitions) are listed, one per row. AUROCs use three decimal places, gaps four. The partition seen earlier, used before the protocol, is excluded from primary estimates; reference-pipeline values for it came later. Earlier-pipeline rows are supplementary. That pipeline had been used before the protocol on the previously used partition, while results for the ten new partitions postdated protocol lock. The identity residual, shown in scientific notation, is the mechanism identity estimate minus Δ<sub>select</sub>.

| Feature set | Pooling | Partition | Status | AUROC A | AUROC A-restricted | AUROC B | AUROC C | Δ<sub>select</sub> | Δ<sub>images</sub> | Δ<sub>train</sub> | Identity residual |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Split 1 | Primary grid | 0.912 | 0.807 | 0.818 | 0.810 | 0.1057 | −0.0116 | 0.0080 | 9.7e-17 |
| DINOv2-B/14 reference | Max | Split 2 | Primary grid | 0.913 | 0.812 | 0.822 | 0.811 | 0.1005 | −0.0099 | 0.0112 | 8.3e-17 |
| DINOv2-B/14 reference | Max | Split 3 | Primary grid | 0.911 | 0.809 | 0.820 | 0.803 | 0.1021 | −0.0115 | 0.0171 | 8.3e-17 |
| DINOv2-B/14 reference | Max | Split 4 | Primary grid | 0.912 | 0.806 | 0.815 | 0.810 | 0.1054 | −0.0087 | 0.0048 | 9.7e-17 |
| DINOv2-B/14 reference | Max | Split 5 | Primary grid | 0.914 | 0.811 | 0.821 | 0.799 | 0.1030 | −0.0105 | 0.0216 | 5.6e-17 |
| DINOv2-B/14 reference | Max | Split 6 | Primary grid | 0.914 | 0.815 | 0.823 | 0.811 | 0.0992 | −0.0084 | 0.0123 | 6.9e-17 |
| DINOv2-B/14 reference | Max | Split 7 | Primary grid | 0.912 | 0.810 | 0.820 | 0.800 | 0.1022 | −0.0098 | 0.0193 | 0.0e+00 |
| DINOv2-B/14 reference | Max | Split 8 | Primary grid | 0.916 | 0.818 | 0.828 | 0.803 | 0.0982 | −0.0099 | 0.0242 | 5.6e-17 |
| DINOv2-B/14 reference | Max | Split 9 | Primary grid | 0.912 | 0.810 | 0.819 | 0.814 | 0.1020 | −0.0093 | 0.0052 | 2.8e-17 |
| DINOv2-B/14 reference | Max | Split 10 | Primary grid | 0.915 | 0.813 | 0.824 | 0.814 | 0.1020 | −0.0110 | 0.0108 | 1.8e-16 |
| DINOv2-B/14 reference | Max | Exploratory partition | Previously used partition (seen before protocol) | 0.913 | 0.811 | 0.821 | 0.801 | 0.1015 | −0.0096 | 0.0200 | 8.3e-17 |
| DINOv2-B/14 reference | Mean | Split 1 | Primary grid | 0.903 | 0.796 | 0.801 | 0.807 | 0.1065 | −0.0051 | −0.0054 | 1.4e-17 |
| DINOv2-B/14 reference | Mean | Split 2 | Primary grid | 0.903 | 0.799 | 0.803 | 0.806 | 0.1044 | −0.0043 | −0.0027 | 1.9e-16 |
| DINOv2-B/14 reference | Mean | Split 3 | Primary grid | 0.901 | 0.796 | 0.800 | 0.799 | 0.1044 | −0.0041 | 0.0011 | 0.0e+00 |
| DINOv2-B/14 reference | Mean | Split 4 | Primary grid | 0.900 | 0.790 | 0.794 | 0.794 | 0.1098 | −0.0035 | −0.0002 | 1.4e-17 |
| DINOv2-B/14 reference | Mean | Split 5 | Primary grid | 0.903 | 0.794 | 0.800 | 0.806 | 0.1083 | −0.0060 | −0.0052 | 2.8e-17 |
| DINOv2-B/14 reference | Mean | Split 6 | Primary grid | 0.903 | 0.803 | 0.806 | 0.814 | 0.1000 | −0.0029 | −0.0077 | 1.5e-16 |
| DINOv2-B/14 reference | Mean | Split 7 | Primary grid | 0.901 | 0.796 | 0.800 | 0.808 | 0.1057 | −0.0045 | −0.0081 | 2.4e-16 |
| DINOv2-B/14 reference | Mean | Split 8 | Primary grid | 0.904 | 0.798 | 0.807 | 0.792 | 0.1059 | −0.0086 | 0.0149 | 8.3e-17 |
| DINOv2-B/14 reference | Mean | Split 9 | Primary grid | 0.902 | 0.795 | 0.800 | 0.804 | 0.1068 | −0.0045 | −0.0039 | 4.2e-17 |
| DINOv2-B/14 reference | Mean | Split 10 | Primary grid | 0.905 | 0.798 | 0.802 | 0.799 | 0.1071 | −0.0039 | 0.0021 | 5.6e-17 |
| DINOv2-B/14 reference | Mean | Exploratory partition | Previously used partition (seen before protocol) | 0.902 | 0.795 | 0.801 | 0.808 | 0.1066 | −0.0052 | −0.0076 | 1.4e-17 |
| CLIP ViT-B/16 | Max | Split 1 | Primary grid | 0.918 | 0.795 | 0.797 | 0.804 | 0.1230 | −0.0017 | −0.0069 | 1.7e-16 |
| CLIP ViT-B/16 | Max | Split 2 | Primary grid | 0.921 | 0.807 | 0.808 | 0.824 | 0.1149 | −0.0018 | −0.0158 | 5.6e-17 |
| CLIP ViT-B/16 | Max | Split 3 | Primary grid | 0.919 | 0.799 | 0.800 | 0.818 | 0.1205 | −0.0019 | −0.0178 | 9.7e-17 |
| CLIP ViT-B/16 | Max | Split 4 | Primary grid | 0.921 | 0.800 | 0.802 | 0.820 | 0.1200 | −0.0013 | −0.0185 | 1.2e-16 |
| CLIP ViT-B/16 | Max | Split 5 | Primary grid | 0.919 | 0.800 | 0.802 | 0.820 | 0.1189 | −0.0018 | −0.0183 | 8.3e-17 |
| CLIP ViT-B/16 | Max | Split 6 | Primary grid | 0.918 | 0.801 | 0.803 | 0.827 | 0.1169 | −0.0016 | −0.0245 | 8.3e-17 |
| CLIP ViT-B/16 | Max | Split 7 | Primary grid | 0.921 | 0.802 | 0.805 | 0.801 | 0.1189 | −0.0022 | 0.0034 | 2.8e-17 |
| CLIP ViT-B/16 | Max | Split 8 | Primary grid | 0.919 | 0.798 | 0.801 | 0.813 | 0.1211 | −0.0023 | −0.0120 | 6.9e-17 |
| CLIP ViT-B/16 | Max | Split 9 | Primary grid | 0.922 | 0.809 | 0.810 | 0.829 | 0.1131 | −0.0010 | −0.0195 | 5.6e-17 |
| CLIP ViT-B/16 | Max | Split 10 | Primary grid | 0.916 | 0.790 | 0.793 | 0.781 | 0.1259 | −0.0029 | 0.0114 | 5.6e-17 |
| CLIP ViT-B/16 | Max | Exploratory partition | Previously used partition (seen before protocol) | 0.920 | 0.801 | 0.803 | 0.819 | 0.1185 | −0.0014 | −0.0164 | 8.3e-17 |
| CLIP ViT-B/16 | Mean | Split 1 | Primary grid | 0.907 | 0.782 | 0.778 | 0.782 | 0.1250 | 0.0045 | −0.0049 | 1.9e-16 |
| CLIP ViT-B/16 | Mean | Split 2 | Primary grid | 0.910 | 0.791 | 0.790 | 0.804 | 0.1192 | 0.0006 | −0.0139 | 2.8e-17 |
| CLIP ViT-B/16 | Mean | Split 3 | Primary grid | 0.908 | 0.785 | 0.781 | 0.778 | 0.1232 | 0.0044 | 0.0025 | 2.8e-17 |
| CLIP ViT-B/16 | Mean | Split 4 | Primary grid | 0.911 | 0.790 | 0.787 | 0.802 | 0.1203 | 0.0032 | −0.0152 | 2.8e-17 |
| CLIP ViT-B/16 | Mean | Split 5 | Primary grid | 0.909 | 0.788 | 0.785 | 0.800 | 0.1209 | 0.0029 | −0.0147 | 5.6e-17 |
| CLIP ViT-B/16 | Mean | Split 6 | Primary grid | 0.907 | 0.787 | 0.784 | 0.791 | 0.1197 | 0.0033 | −0.0077 | 5.6e-17 |
| CLIP ViT-B/16 | Mean | Split 7 | Primary grid | 0.910 | 0.789 | 0.787 | 0.775 | 0.1211 | 0.0019 | 0.0124 | 5.6e-17 |
| CLIP ViT-B/16 | Mean | Split 8 | Primary grid | 0.910 | 0.787 | 0.784 | 0.790 | 0.1225 | 0.0034 | −0.0059 | 2.8e-17 |
| CLIP ViT-B/16 | Mean | Split 9 | Primary grid | 0.910 | 0.793 | 0.790 | 0.806 | 0.1171 | 0.0024 | −0.0159 | 6.9e-17 |
| CLIP ViT-B/16 | Mean | Split 10 | Primary grid | 0.905 | 0.775 | 0.771 | 0.779 | 0.1301 | 0.0033 | −0.0072 | 8.3e-17 |
| CLIP ViT-B/16 | Mean | Exploratory partition | Previously used partition (seen before protocol) | 0.908 | 0.787 | 0.785 | 0.799 | 0.1216 | 0.0016 | −0.0140 | 0.0e+00 |
| ConvNeXt-Base | Max | Split 1 | Primary grid | 0.915 | 0.797 | 0.798 | 0.814 | 0.1181 | −0.0011 | −0.0159 | 1.4e-17 |
| ConvNeXt-Base | Max | Split 2 | Primary grid | 0.919 | 0.801 | 0.802 | 0.814 | 0.1183 | −0.0013 | −0.0125 | 1.1e-16 |
| ConvNeXt-Base | Max | Split 3 | Primary grid | 0.916 | 0.796 | 0.798 | 0.812 | 0.1204 | −0.0024 | −0.0144 | 6.9e-17 |
| ConvNeXt-Base | Max | Split 4 | Primary grid | 0.917 | 0.799 | 0.800 | 0.810 | 0.1180 | −0.0005 | −0.0099 | 2.8e-17 |
| ConvNeXt-Base | Max | Split 5 | Primary grid | 0.917 | 0.799 | 0.800 | 0.808 | 0.1179 | −0.0007 | −0.0083 | 1.4e-16 |
| ConvNeXt-Base | Max | Split 6 | Primary grid | 0.911 | 0.792 | 0.794 | 0.795 | 0.1188 | −0.0022 | −0.0008 | 6.9e-17 |
| ConvNeXt-Base | Max | Split 7 | Primary grid | 0.917 | 0.806 | 0.806 | 0.819 | 0.1113 | −0.0005 | −0.0128 | 4.2e-17 |
| ConvNeXt-Base | Max | Split 8 | Primary grid | 0.913 | 0.789 | 0.792 | 0.807 | 0.1232 | −0.0028 | −0.0147 | 1.9e-16 |
| ConvNeXt-Base | Max | Split 9 | Primary grid | 0.916 | 0.803 | 0.804 | 0.814 | 0.1133 | −0.0011 | −0.0104 | 8.3e-17 |
| ConvNeXt-Base | Max | Split 10 | Primary grid | 0.914 | 0.792 | 0.794 | 0.802 | 0.1217 | −0.0017 | −0.0086 | 5.6e-17 |
| ConvNeXt-Base | Max | Exploratory partition | Previously used partition (seen before protocol) | 0.919 | 0.806 | 0.807 | 0.815 | 0.1131 | −0.0015 | −0.0076 | 2.8e-17 |
| ConvNeXt-Base | Mean | Split 1 | Primary grid | 0.904 | 0.780 | 0.776 | 0.794 | 0.1240 | 0.0043 | −0.0176 | 1.2e-16 |
| ConvNeXt-Base | Mean | Split 2 | Primary grid | 0.907 | 0.777 | 0.772 | 0.790 | 0.1308 | 0.0043 | −0.0175 | 5.6e-17 |
| ConvNeXt-Base | Mean | Split 3 | Primary grid | 0.906 | 0.779 | 0.774 | 0.790 | 0.1266 | 0.0057 | −0.0161 | 1.4e-16 |
| ConvNeXt-Base | Mean | Split 4 | Primary grid | 0.902 | 0.775 | 0.774 | 0.793 | 0.1269 | 0.0012 | −0.0192 | 0.0e+00 |
| ConvNeXt-Base | Mean | Split 5 | Primary grid | 0.906 | 0.775 | 0.772 | 0.786 | 0.1308 | 0.0032 | −0.0141 | 1.4e-16 |
| ConvNeXt-Base | Mean | Split 6 | Primary grid | 0.898 | 0.769 | 0.766 | 0.783 | 0.1287 | 0.0039 | −0.0173 | 8.3e-17 |
| ConvNeXt-Base | Mean | Split 7 | Primary grid | 0.905 | 0.781 | 0.784 | 0.786 | 0.1238 | −0.0027 | −0.0022 | 2.8e-16 |
| ConvNeXt-Base | Mean | Split 8 | Primary grid | 0.905 | 0.781 | 0.782 | 0.784 | 0.1232 | −0.0009 | −0.0016 | 1.1e-16 |
| ConvNeXt-Base | Mean | Split 9 | Primary grid | 0.905 | 0.780 | 0.776 | 0.792 | 0.1242 | 0.0041 | −0.0156 | 0.0e+00 |
| ConvNeXt-Base | Mean | Split 10 | Primary grid | 0.902 | 0.781 | 0.777 | 0.786 | 0.1212 | 0.0042 | −0.0090 | 0.0e+00 |
| ConvNeXt-Base | Mean | Exploratory partition | Previously used partition (seen before protocol) | 0.904 | 0.782 | 0.782 | 0.791 | 0.1212 | 0.0002 | −0.0087 | 1.1e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 1 | Supplementary earlier pipeline | 0.890 | 0.777 | 0.786 | 0.771 | 0.1123 | −0.0081 | 0.0149 | 5.6e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 2 | Supplementary earlier pipeline | 0.885 | 0.778 | 0.786 | 0.786 | 0.1076 | −0.0076 | −0.0003 | 2.4e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 3 | Supplementary earlier pipeline | 0.888 | 0.781 | 0.790 | 0.788 | 0.1074 | −0.0090 | 0.0015 | 1.2e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 4 | Supplementary earlier pipeline | 0.893 | 0.787 | 0.795 | 0.799 | 0.1060 | −0.0083 | −0.0040 | 6.9e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 5 | Supplementary earlier pipeline | 0.893 | 0.788 | 0.799 | 0.795 | 0.1049 | −0.0103 | 0.0033 | 8.3e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 6 | Supplementary earlier pipeline | 0.893 | 0.786 | 0.794 | 0.794 | 0.1076 | −0.0081 | −0.0002 | 1.5e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 7 | Supplementary earlier pipeline | 0.891 | 0.782 | 0.790 | 0.792 | 0.1089 | −0.0080 | −0.0022 | 4.2e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 8 | Supplementary earlier pipeline | 0.893 | 0.791 | 0.799 | 0.780 | 0.1019 | −0.0077 | 0.0188 | 2.2e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 9 | Supplementary earlier pipeline | 0.889 | 0.778 | 0.787 | 0.783 | 0.1114 | −0.0096 | 0.0046 | 9.7e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 10 | Supplementary earlier pipeline | 0.891 | 0.780 | 0.790 | 0.775 | 0.1101 | −0.0093 | 0.0149 | 1.2e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Exploratory partition | Supplementary earlier pipeline; exploratory (seen before protocol) | 0.889 | 0.780 | 0.790 | 0.783 | 0.1095 | −0.0103 | 0.0068 | 5.6e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 1 | Supplementary earlier pipeline | 0.877 | 0.759 | 0.760 | 0.746 | 0.1179 | −0.0017 | 0.0149 | 2.8e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 2 | Supplementary earlier pipeline | 0.873 | 0.759 | 0.761 | 0.757 | 0.1135 | −0.0018 | 0.0038 | 1.1e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 3 | Supplementary earlier pipeline | 0.878 | 0.769 | 0.767 | 0.762 | 0.1081 | 0.0028 | 0.0045 | 5.6e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 4 | Supplementary earlier pipeline | 0.881 | 0.771 | 0.771 | 0.775 | 0.1093 | 0.0006 | −0.0038 | 8.3e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 5 | Supplementary earlier pipeline | 0.882 | 0.775 | 0.777 | 0.774 | 0.1070 | −0.0021 | 0.0024 | 2.8e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 6 | Supplementary earlier pipeline | 0.881 | 0.772 | 0.772 | 0.781 | 0.1085 | 0.0001 | −0.0092 | 1.9e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 7 | Supplementary earlier pipeline | 0.879 | 0.766 | 0.766 | 0.761 | 0.1129 | −0.0002 | 0.0049 | 4.2e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 8 | Supplementary earlier pipeline | 0.881 | 0.775 | 0.776 | 0.764 | 0.1059 | −0.0014 | 0.0125 | 1.2e-16 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 9 | Supplementary earlier pipeline | 0.877 | 0.762 | 0.763 | 0.766 | 0.1148 | −0.0004 | −0.0030 | 6.9e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 10 | Supplementary earlier pipeline | 0.879 | 0.765 | 0.766 | 0.755 | 0.1136 | −0.0011 | 0.0114 | 9.7e-17 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Exploratory partition | Supplementary earlier pipeline; exploratory (seen before protocol) | 0.877 | 0.763 | 0.765 | 0.770 | 0.1141 | −0.0023 | −0.0048 | 8.3e-17 |


### Table S1.2. Comprehensive grid: sensitivity and achieved specificity for the 0.90 specificity target

Sensitivity at the 0.90 specificity target (90th-percentile threshold rule) and achieved specificity for each configuration, from pooled out-of-fold patient scores.

| Feature set | Pooling | Partition | Sens. A | Spec. A | Sens. A-restricted | Spec. A-restricted | Sens. B | Spec. B | Sens. C | Spec. C |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Split 1 | 0.720 | 0.903 | 0.502 | 0.900 | 0.513 | 0.914 | 0.487 | 0.914 |
| DINOv2-B/14 reference | Max | Split 2 | 0.733 | 0.910 | 0.491 | 0.921 | 0.513 | 0.907 | 0.512 | 0.900 |
| DINOv2-B/14 reference | Max | Split 3 | 0.733 | 0.905 | 0.501 | 0.893 | 0.504 | 0.907 | 0.507 | 0.907 |
| DINOv2-B/14 reference | Max | Split 4 | 0.739 | 0.892 | 0.515 | 0.893 | 0.521 | 0.893 | 0.509 | 0.914 |
| DINOv2-B/14 reference | Max | Split 5 | 0.739 | 0.889 | 0.498 | 0.921 | 0.519 | 0.929 | 0.527 | 0.879 |
| DINOv2-B/14 reference | Max | Split 6 | 0.729 | 0.901 | 0.509 | 0.907 | 0.519 | 0.893 | 0.532 | 0.893 |
| DINOv2-B/14 reference | Max | Split 7 | 0.725 | 0.904 | 0.527 | 0.900 | 0.535 | 0.900 | 0.512 | 0.900 |
| DINOv2-B/14 reference | Max | Split 8 | 0.748 | 0.897 | 0.484 | 0.929 | 0.502 | 0.929 | 0.504 | 0.893 |
| DINOv2-B/14 reference | Max | Split 9 | 0.725 | 0.899 | 0.493 | 0.907 | 0.532 | 0.900 | 0.526 | 0.886 |
| DINOv2-B/14 reference | Max | Split 10 | 0.729 | 0.910 | 0.510 | 0.914 | 0.523 | 0.914 | 0.519 | 0.893 |
| DINOv2-B/14 reference | Max | Exploratory partition | 0.737 | 0.900 | 0.518 | 0.879 | 0.543 | 0.871 | 0.491 | 0.921 |
| DINOv2-B/14 reference | Mean | Split 1 | 0.664 | 0.908 | 0.411 | 0.900 | 0.412 | 0.900 | 0.481 | 0.921 |
| DINOv2-B/14 reference | Mean | Split 2 | 0.667 | 0.915 | 0.400 | 0.914 | 0.417 | 0.914 | 0.474 | 0.907 |
| DINOv2-B/14 reference | Mean | Split 3 | 0.675 | 0.905 | 0.403 | 0.900 | 0.428 | 0.886 | 0.476 | 0.893 |
| DINOv2-B/14 reference | Mean | Split 4 | 0.705 | 0.893 | 0.445 | 0.893 | 0.445 | 0.879 | 0.471 | 0.900 |
| DINOv2-B/14 reference | Mean | Split 5 | 0.687 | 0.900 | 0.404 | 0.893 | 0.421 | 0.921 | 0.484 | 0.914 |
| DINOv2-B/14 reference | Mean | Split 6 | 0.681 | 0.903 | 0.434 | 0.879 | 0.431 | 0.893 | 0.501 | 0.900 |
| DINOv2-B/14 reference | Mean | Split 7 | 0.675 | 0.904 | 0.409 | 0.900 | 0.442 | 0.907 | 0.456 | 0.914 |
| DINOv2-B/14 reference | Mean | Split 8 | 0.701 | 0.903 | 0.412 | 0.907 | 0.400 | 0.921 | 0.457 | 0.900 |
| DINOv2-B/14 reference | Mean | Split 9 | 0.692 | 0.901 | 0.404 | 0.907 | 0.421 | 0.921 | 0.490 | 0.900 |
| DINOv2-B/14 reference | Mean | Split 10 | 0.697 | 0.907 | 0.420 | 0.893 | 0.432 | 0.879 | 0.462 | 0.907 |
| DINOv2-B/14 reference | Mean | Exploratory partition | 0.681 | 0.903 | 0.454 | 0.857 | 0.456 | 0.857 | 0.434 | 0.936 |
| CLIP ViT-B/16 | Max | Split 1 | 0.784 | 0.901 | 0.473 | 0.900 | 0.471 | 0.900 | 0.493 | 0.879 |
| CLIP ViT-B/16 | Max | Split 2 | 0.782 | 0.904 | 0.479 | 0.907 | 0.477 | 0.907 | 0.476 | 0.907 |
| CLIP ViT-B/16 | Max | Split 3 | 0.778 | 0.897 | 0.453 | 0.921 | 0.453 | 0.921 | 0.502 | 0.907 |
| CLIP ViT-B/16 | Max | Split 4 | 0.782 | 0.904 | 0.470 | 0.907 | 0.470 | 0.907 | 0.491 | 0.907 |
| CLIP ViT-B/16 | Max | Split 5 | 0.782 | 0.904 | 0.504 | 0.907 | 0.504 | 0.907 | 0.515 | 0.886 |
| CLIP ViT-B/16 | Max | Split 6 | 0.776 | 0.911 | 0.499 | 0.879 | 0.499 | 0.879 | 0.477 | 0.900 |
| CLIP ViT-B/16 | Max | Split 7 | 0.768 | 0.908 | 0.496 | 0.893 | 0.496 | 0.893 | 0.510 | 0.871 |
| CLIP ViT-B/16 | Max | Split 8 | 0.762 | 0.905 | 0.418 | 0.907 | 0.418 | 0.907 | 0.471 | 0.929 |
| CLIP ViT-B/16 | Max | Split 9 | 0.784 | 0.914 | 0.509 | 0.879 | 0.510 | 0.879 | 0.521 | 0.914 |
| CLIP ViT-B/16 | Max | Split 10 | 0.778 | 0.895 | 0.533 | 0.843 | 0.535 | 0.843 | 0.479 | 0.893 |
| CLIP ViT-B/16 | Max | Exploratory partition | 0.768 | 0.896 | 0.474 | 0.893 | 0.474 | 0.893 | 0.481 | 0.914 |
| CLIP ViT-B/16 | Mean | Split 1 | 0.751 | 0.905 | 0.414 | 0.914 | 0.372 | 0.921 | 0.425 | 0.893 |
| CLIP ViT-B/16 | Mean | Split 2 | 0.726 | 0.908 | 0.400 | 0.907 | 0.389 | 0.900 | 0.425 | 0.914 |
| CLIP ViT-B/16 | Mean | Split 3 | 0.742 | 0.903 | 0.392 | 0.893 | 0.376 | 0.886 | 0.411 | 0.871 |
| CLIP ViT-B/16 | Mean | Split 4 | 0.750 | 0.908 | 0.434 | 0.900 | 0.393 | 0.929 | 0.420 | 0.914 |
| CLIP ViT-B/16 | Mean | Split 5 | 0.748 | 0.911 | 0.412 | 0.893 | 0.403 | 0.893 | 0.462 | 0.886 |
| CLIP ViT-B/16 | Mean | Split 6 | 0.736 | 0.904 | 0.404 | 0.879 | 0.420 | 0.871 | 0.421 | 0.893 |
| CLIP ViT-B/16 | Mean | Split 7 | 0.728 | 0.915 | 0.420 | 0.886 | 0.404 | 0.886 | 0.437 | 0.864 |
| CLIP ViT-B/16 | Mean | Split 8 | 0.726 | 0.907 | 0.390 | 0.914 | 0.350 | 0.914 | 0.403 | 0.914 |
| CLIP ViT-B/16 | Mean | Split 9 | 0.728 | 0.901 | 0.404 | 0.900 | 0.425 | 0.900 | 0.432 | 0.907 |
| CLIP ViT-B/16 | Mean | Split 10 | 0.740 | 0.896 | 0.428 | 0.879 | 0.446 | 0.864 | 0.400 | 0.886 |
| CLIP ViT-B/16 | Mean | Exploratory partition | 0.729 | 0.903 | 0.404 | 0.907 | 0.376 | 0.914 | 0.434 | 0.907 |
| ConvNeXt-Base | Max | Split 1 | 0.768 | 0.897 | 0.428 | 0.900 | 0.428 | 0.900 | 0.440 | 0.907 |
| ConvNeXt-Base | Max | Split 2 | 0.767 | 0.908 | 0.434 | 0.893 | 0.434 | 0.893 | 0.465 | 0.893 |
| ConvNeXt-Base | Max | Split 3 | 0.770 | 0.901 | 0.468 | 0.871 | 0.468 | 0.871 | 0.462 | 0.900 |
| ConvNeXt-Base | Max | Split 4 | 0.768 | 0.895 | 0.420 | 0.871 | 0.420 | 0.871 | 0.459 | 0.886 |
| ConvNeXt-Base | Max | Split 5 | 0.779 | 0.899 | 0.473 | 0.886 | 0.473 | 0.886 | 0.411 | 0.900 |
| ConvNeXt-Base | Max | Split 6 | 0.773 | 0.904 | 0.476 | 0.850 | 0.476 | 0.850 | 0.431 | 0.879 |
| ConvNeXt-Base | Max | Split 7 | 0.767 | 0.903 | 0.460 | 0.886 | 0.460 | 0.886 | 0.398 | 0.929 |
| ConvNeXt-Base | Max | Split 8 | 0.762 | 0.895 | 0.448 | 0.907 | 0.448 | 0.907 | 0.423 | 0.900 |
| ConvNeXt-Base | Max | Split 9 | 0.784 | 0.900 | 0.467 | 0.921 | 0.467 | 0.921 | 0.426 | 0.900 |
| ConvNeXt-Base | Max | Split 10 | 0.753 | 0.908 | 0.459 | 0.879 | 0.459 | 0.879 | 0.456 | 0.857 |
| ConvNeXt-Base | Max | Exploratory partition | 0.770 | 0.900 | 0.446 | 0.879 | 0.446 | 0.879 | 0.414 | 0.907 |
| ConvNeXt-Base | Mean | Split 1 | 0.714 | 0.896 | 0.350 | 0.879 | 0.344 | 0.886 | 0.344 | 0.921 |
| ConvNeXt-Base | Mean | Split 2 | 0.719 | 0.903 | 0.393 | 0.886 | 0.390 | 0.886 | 0.364 | 0.893 |
| ConvNeXt-Base | Mean | Split 3 | 0.703 | 0.910 | 0.365 | 0.886 | 0.379 | 0.850 | 0.383 | 0.893 |
| ConvNeXt-Base | Mean | Split 4 | 0.736 | 0.897 | 0.325 | 0.900 | 0.330 | 0.879 | 0.361 | 0.900 |
| ConvNeXt-Base | Mean | Split 5 | 0.726 | 0.910 | 0.369 | 0.871 | 0.365 | 0.864 | 0.348 | 0.914 |
| ConvNeXt-Base | Mean | Split 6 | 0.706 | 0.896 | 0.397 | 0.871 | 0.392 | 0.864 | 0.375 | 0.900 |
| ConvNeXt-Base | Mean | Split 7 | 0.728 | 0.897 | 0.364 | 0.900 | 0.370 | 0.900 | 0.350 | 0.900 |
| ConvNeXt-Base | Mean | Split 8 | 0.728 | 0.890 | 0.325 | 0.914 | 0.339 | 0.907 | 0.389 | 0.886 |
| ConvNeXt-Base | Mean | Split 9 | 0.709 | 0.901 | 0.353 | 0.907 | 0.350 | 0.921 | 0.400 | 0.886 |
| ConvNeXt-Base | Mean | Split 10 | 0.712 | 0.899 | 0.379 | 0.879 | 0.370 | 0.886 | 0.397 | 0.893 |
| ConvNeXt-Base | Mean | Exploratory partition | 0.700 | 0.899 | 0.373 | 0.879 | 0.376 | 0.879 | 0.353 | 0.921 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 1 | 0.659 | 0.910 | 0.414 | 0.893 | 0.446 | 0.893 | 0.432 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 2 | 0.673 | 0.892 | 0.421 | 0.914 | 0.434 | 0.921 | 0.487 | 0.907 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 3 | 0.686 | 0.904 | 0.426 | 0.907 | 0.445 | 0.914 | 0.490 | 0.914 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 4 | 0.678 | 0.908 | 0.431 | 0.893 | 0.443 | 0.900 | 0.462 | 0.929 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 5 | 0.697 | 0.901 | 0.426 | 0.907 | 0.451 | 0.907 | 0.499 | 0.907 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 6 | 0.681 | 0.904 | 0.417 | 0.914 | 0.426 | 0.900 | 0.498 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 7 | 0.686 | 0.910 | 0.454 | 0.893 | 0.459 | 0.893 | 0.449 | 0.914 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 8 | 0.686 | 0.911 | 0.392 | 0.921 | 0.406 | 0.907 | 0.463 | 0.886 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 9 | 0.669 | 0.899 | 0.434 | 0.886 | 0.443 | 0.886 | 0.484 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 10 | 0.673 | 0.907 | 0.431 | 0.893 | 0.451 | 0.893 | 0.451 | 0.893 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Exploratory partition | 0.673 | 0.905 | 0.418 | 0.914 | 0.429 | 0.921 | 0.429 | 0.929 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 1 | 0.607 | 0.899 | 0.393 | 0.893 | 0.395 | 0.900 | 0.362 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 2 | 0.610 | 0.899 | 0.381 | 0.879 | 0.390 | 0.886 | 0.400 | 0.907 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 3 | 0.605 | 0.903 | 0.365 | 0.907 | 0.378 | 0.893 | 0.453 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 4 | 0.613 | 0.904 | 0.376 | 0.914 | 0.358 | 0.914 | 0.425 | 0.914 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 5 | 0.628 | 0.896 | 0.409 | 0.907 | 0.376 | 0.914 | 0.392 | 0.936 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 6 | 0.622 | 0.892 | 0.373 | 0.879 | 0.370 | 0.907 | 0.434 | 0.893 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 7 | 0.633 | 0.899 | 0.362 | 0.907 | 0.370 | 0.893 | 0.412 | 0.879 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 8 | 0.614 | 0.912 | 0.370 | 0.907 | 0.344 | 0.921 | 0.407 | 0.914 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 9 | 0.621 | 0.904 | 0.392 | 0.879 | 0.401 | 0.871 | 0.412 | 0.893 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 10 | 0.617 | 0.896 | 0.373 | 0.886 | 0.369 | 0.921 | 0.431 | 0.914 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Exploratory partition | 0.624 | 0.893 | 0.373 | 0.886 | 0.339 | 0.914 | 0.379 | 0.893 |


### Table S1.3. Comprehensive grid: calibration intercept and slope for every configuration

For each configuration: calibration slope (primary) and intercept (descriptive; prevalence varies across cohorts).

| Feature set | Pooling | Partition | Slope A | Slope A-restricted | Slope B | Slope C | Intercept A | Intercept A-restricted | Intercept B | Intercept C |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Split 1 | 1.169 | 0.767 | 0.798 | 1.308 | −0.232 | 1.038 | 1.063 | −0.475 |
| DINOv2-B/14 reference | Max | Split 2 | 1.172 | 0.769 | 0.793 | 1.367 | −0.238 | 1.043 | 1.068 | −0.540 |
| DINOv2-B/14 reference | Max | Split 3 | 1.151 | 0.753 | 0.785 | 1.286 | −0.257 | 1.033 | 1.057 | −0.435 |
| DINOv2-B/14 reference | Max | Split 4 | 1.153 | 0.742 | 0.764 | 1.345 | −0.271 | 1.024 | 1.044 | −0.534 |
| DINOv2-B/14 reference | Max | Split 5 | 1.174 | 0.775 | 0.804 | 1.390 | −0.299 | 0.993 | 1.016 | −0.629 |
| DINOv2-B/14 reference | Max | Split 6 | 1.172 | 0.773 | 0.790 | 1.136 | −0.280 | 1.009 | 1.033 | −0.267 |
| DINOv2-B/14 reference | Max | Split 7 | 1.162 | 0.759 | 0.784 | 1.132 | −0.258 | 1.035 | 1.056 | −0.258 |
| DINOv2-B/14 reference | Max | Split 8 | 1.191 | 0.787 | 0.816 | 1.403 | −0.273 | 1.005 | 1.026 | −0.666 |
| DINOv2-B/14 reference | Max | Split 9 | 1.153 | 0.753 | 0.775 | 1.625 | −0.242 | 1.039 | 1.062 | −0.888 |
| DINOv2-B/14 reference | Max | Split 10 | 1.188 | 0.768 | 0.795 | 1.661 | −0.276 | 1.007 | 1.030 | −0.971 |
| DINOv2-B/14 reference | Max | Exploratory partition | 1.156 | 0.762 | 0.785 | 1.324 | −0.272 | 1.018 | 1.042 | −0.483 |
| DINOv2-B/14 reference | Mean | Split 1 | 1.269 | 0.877 | 0.869 | 1.755 | 0.242 | 1.388 | 1.301 | −0.798 |
| DINOv2-B/14 reference | Mean | Split 2 | 1.281 | 0.873 | 0.863 | 1.713 | 0.238 | 1.393 | 1.307 | −0.754 |
| DINOv2-B/14 reference | Mean | Split 3 | 1.248 | 0.858 | 0.847 | 1.637 | 0.214 | 1.377 | 1.291 | −0.651 |
| DINOv2-B/14 reference | Mean | Split 4 | 1.232 | 0.827 | 0.820 | 1.341 | 0.195 | 1.364 | 1.279 | −0.301 |
| DINOv2-B/14 reference | Mean | Split 5 | 1.268 | 0.868 | 0.868 | 1.720 | 0.181 | 1.344 | 1.255 | −0.799 |
| DINOv2-B/14 reference | Mean | Split 6 | 1.268 | 0.880 | 0.864 | 1.783 | 0.199 | 1.363 | 1.271 | −0.861 |
| DINOv2-B/14 reference | Mean | Split 7 | 1.262 | 0.863 | 0.851 | 1.740 | 0.214 | 1.381 | 1.292 | −0.809 |
| DINOv2-B/14 reference | Mean | Split 8 | 1.277 | 0.873 | 0.879 | 1.432 | 0.202 | 1.357 | 1.269 | −0.454 |
| DINOv2-B/14 reference | Mean | Split 9 | 1.257 | 0.854 | 0.840 | 1.685 | 0.232 | 1.383 | 1.297 | −0.722 |
| DINOv2-B/14 reference | Mean | Split 10 | 1.279 | 0.856 | 0.848 | 1.694 | 0.207 | 1.354 | 1.270 | −0.773 |
| DINOv2-B/14 reference | Mean | Exploratory partition | 1.250 | 0.854 | 0.847 | 1.716 | 0.210 | 1.369 | 1.284 | −0.755 |
| CLIP ViT-B/16 | Max | Split 1 | 1.140 | 0.663 | 0.654 | 1.400 | −0.276 | 0.978 | 0.996 | −0.588 |
| CLIP ViT-B/16 | Max | Split 2 | 1.172 | 0.700 | 0.697 | 1.511 | −0.293 | 0.961 | 0.975 | −0.755 |
| CLIP ViT-B/16 | Max | Split 3 | 1.138 | 0.678 | 0.668 | 1.506 | −0.277 | 0.964 | 0.985 | −0.730 |
| CLIP ViT-B/16 | Max | Split 4 | 1.152 | 0.684 | 0.676 | 1.488 | −0.303 | 0.949 | 0.966 | −0.739 |
| CLIP ViT-B/16 | Max | Split 5 | 1.145 | 0.673 | 0.667 | 1.484 | −0.295 | 0.967 | 0.985 | −0.726 |
| CLIP ViT-B/16 | Max | Split 6 | 1.129 | 0.677 | 0.665 | 1.524 | −0.283 | 0.972 | 0.993 | −0.759 |
| CLIP ViT-B/16 | Max | Split 7 | 1.160 | 0.693 | 0.688 | 1.226 | −0.279 | 0.964 | 0.982 | −0.354 |
| CLIP ViT-B/16 | Max | Split 8 | 1.147 | 0.673 | 0.668 | 1.419 | −0.280 | 0.968 | 0.985 | −0.635 |
| CLIP ViT-B/16 | Max | Split 9 | 1.170 | 0.711 | 0.699 | 1.556 | −0.289 | 0.957 | 0.979 | −0.795 |
| CLIP ViT-B/16 | Max | Split 10 | 1.104 | 0.639 | 0.636 | 1.088 | −0.293 | 0.975 | 0.991 | −0.216 |
| CLIP ViT-B/16 | Max | Exploratory partition | 1.151 | 0.695 | 0.686 | 1.514 | −0.280 | 0.967 | 0.985 | −0.726 |
| CLIP ViT-B/16 | Mean | Split 1 | 1.191 | 0.704 | 0.674 | 1.364 | 0.185 | 1.294 | 1.206 | −0.333 |
| CLIP ViT-B/16 | Mean | Split 2 | 1.220 | 0.734 | 0.717 | 1.466 | 0.178 | 1.289 | 1.192 | −0.475 |
| CLIP ViT-B/16 | Mean | Split 3 | 1.192 | 0.716 | 0.686 | 1.252 | 0.182 | 1.285 | 1.196 | −0.213 |
| CLIP ViT-B/16 | Mean | Split 4 | 1.214 | 0.735 | 0.709 | 1.462 | 0.164 | 1.268 | 1.175 | −0.490 |
| CLIP ViT-B/16 | Mean | Split 5 | 1.199 | 0.711 | 0.687 | 1.449 | 0.158 | 1.280 | 1.191 | −0.462 |
| CLIP ViT-B/16 | Mean | Split 6 | 1.172 | 0.710 | 0.682 | 1.584 | 0.177 | 1.291 | 1.203 | −0.639 |
| CLIP ViT-B/16 | Mean | Split 7 | 1.214 | 0.729 | 0.708 | 1.189 | 0.187 | 1.290 | 1.197 | −0.098 |
| CLIP ViT-B/16 | Mean | Split 8 | 1.209 | 0.717 | 0.691 | 1.383 | 0.187 | 1.287 | 1.197 | −0.375 |
| CLIP ViT-B/16 | Mean | Split 9 | 1.214 | 0.743 | 0.716 | 1.519 | 0.175 | 1.286 | 1.191 | −0.529 |
| CLIP ViT-B/16 | Mean | Split 10 | 1.151 | 0.671 | 0.649 | 1.356 | 0.154 | 1.279 | 1.195 | −0.367 |
| CLIP ViT-B/16 | Mean | Exploratory partition | 1.203 | 0.736 | 0.712 | 1.476 | 0.182 | 1.293 | 1.200 | −0.456 |
| ConvNeXt-Base | Max | Split 1 | 1.011 | 0.632 | 0.633 | 1.451 | −0.275 | 0.968 | 0.976 | −0.702 |
| ConvNeXt-Base | Max | Split 2 | 1.064 | 0.665 | 0.667 | 1.475 | −0.276 | 0.944 | 0.952 | −0.750 |
| ConvNeXt-Base | Max | Split 3 | 1.020 | 0.635 | 0.639 | 1.419 | −0.254 | 0.973 | 0.982 | −0.660 |
| ConvNeXt-Base | Max | Split 4 | 1.037 | 0.649 | 0.646 | 1.406 | −0.257 | 0.974 | 0.984 | −0.648 |
| ConvNeXt-Base | Max | Split 5 | 1.033 | 0.651 | 0.651 | 1.438 | −0.277 | 0.951 | 0.960 | −0.714 |
| ConvNeXt-Base | Max | Split 6 | 1.056 | 0.656 | 0.662 | 1.150 | −0.270 | 0.993 | 1.000 | −0.302 |
| ConvNeXt-Base | Max | Split 7 | 1.115 | 0.685 | 0.686 | 1.501 | −0.246 | 1.001 | 1.006 | −0.804 |
| ConvNeXt-Base | Max | Split 8 | 1.175 | 0.721 | 0.728 | 1.418 | −0.242 | 1.012 | 1.021 | −0.673 |
| ConvNeXt-Base | Max | Split 9 | 1.029 | 0.650 | 0.649 | 1.459 | −0.268 | 0.976 | 0.985 | −0.713 |
| ConvNeXt-Base | Max | Split 10 | 1.091 | 0.671 | 0.674 | 1.513 | −0.233 | 0.993 | 1.002 | −0.762 |
| ConvNeXt-Base | Max | Exploratory partition | 1.056 | 0.665 | 0.669 | 1.479 | −0.278 | 0.963 | 0.969 | −0.741 |
| ConvNeXt-Base | Mean | Split 1 | 1.061 | 0.668 | 0.652 | 1.408 | 0.168 | 1.279 | 1.191 | −0.395 |
| ConvNeXt-Base | Mean | Split 2 | 1.175 | 0.722 | 0.702 | 1.504 | 0.160 | 1.256 | 1.170 | −0.576 |
| ConvNeXt-Base | Mean | Split 3 | 1.079 | 0.675 | 0.652 | 1.376 | 0.196 | 1.289 | 1.201 | −0.350 |
| ConvNeXt-Base | Mean | Split 4 | 1.120 | 0.691 | 0.677 | 1.377 | 0.176 | 1.298 | 1.209 | −0.367 |
| ConvNeXt-Base | Mean | Split 5 | 1.082 | 0.671 | 0.654 | 1.369 | 0.169 | 1.268 | 1.179 | −0.375 |
| ConvNeXt-Base | Mean | Split 6 | 1.259 | 0.755 | 0.737 | 1.496 | 0.162 | 1.304 | 1.227 | −0.530 |
| ConvNeXt-Base | Mean | Split 7 | 1.158 | 0.704 | 0.698 | 1.551 | 0.184 | 1.307 | 1.215 | −0.632 |
| ConvNeXt-Base | Mean | Split 8 | 1.161 | 0.725 | 0.711 | 1.368 | 0.179 | 1.304 | 1.215 | −0.360 |
| ConvNeXt-Base | Mean | Split 9 | 1.075 | 0.677 | 0.658 | 1.414 | 0.183 | 1.296 | 1.206 | −0.407 |
| ConvNeXt-Base | Mean | Split 10 | 1.216 | 0.750 | 0.725 | 1.356 | 0.197 | 1.308 | 1.225 | −0.364 |
| ConvNeXt-Base | Mean | Exploratory partition | 1.163 | 0.735 | 0.725 | 1.410 | 0.171 | 1.291 | 1.199 | −0.395 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 1 | 1.149 | 0.716 | 0.740 | 0.930 | −0.233 | 1.098 | 1.114 | 0.003 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 2 | 1.125 | 0.704 | 0.725 | 1.047 | −0.254 | 1.111 | 1.132 | −0.145 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 3 | 1.114 | 0.706 | 0.732 | 1.069 | −0.242 | 1.109 | 1.128 | −0.164 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 4 | 1.173 | 0.744 | 0.768 | 1.246 | −0.260 | 1.082 | 1.102 | −0.421 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 5 | 1.159 | 0.737 | 0.769 | 1.010 | −0.273 | 1.073 | 1.094 | −0.158 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 6 | 1.165 | 0.749 | 0.770 | 1.063 | −0.275 | 1.066 | 1.085 | −0.198 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 7 | 1.146 | 0.713 | 0.736 | 0.928 | −0.261 | 1.087 | 1.102 | −0.029 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 8 | 1.179 | 0.762 | 0.785 | 1.100 | −0.272 | 1.081 | 1.101 | −0.238 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 9 | 1.126 | 0.705 | 0.726 | 1.064 | −0.207 | 1.118 | 1.139 | −0.160 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Split 10 | 1.141 | 0.721 | 0.745 | 1.147 | −0.250 | 1.087 | 1.107 | −0.266 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Exploratory partition | 1.144 | 0.708 | 0.739 | 1.135 | −0.249 | 1.100 | 1.117 | −0.276 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 1 | 1.213 | 0.780 | 0.766 | 0.994 | 0.172 | 1.381 | 1.313 | 0.129 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 2 | 1.191 | 0.774 | 0.756 | 1.102 | 0.149 | 1.391 | 1.328 | −0.029 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 3 | 1.206 | 0.802 | 0.771 | 1.506 | 0.162 | 1.393 | 1.324 | −0.522 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 4 | 1.249 | 0.831 | 0.808 | 1.640 | 0.162 | 1.380 | 1.309 | −0.718 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 5 | 1.243 | 0.831 | 0.815 | 1.254 | 0.143 | 1.366 | 1.295 | −0.228 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 6 | 1.240 | 0.840 | 0.817 | 1.722 | 0.146 | 1.367 | 1.291 | −0.835 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 7 | 1.229 | 0.792 | 0.772 | 1.062 | 0.156 | 1.372 | 1.300 | 0.036 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 8 | 1.252 | 0.843 | 0.824 | 1.275 | 0.145 | 1.380 | 1.307 | −0.268 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 9 | 1.201 | 0.777 | 0.752 | 1.176 | 0.190 | 1.395 | 1.330 | −0.092 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Split 10 | 1.216 | 0.796 | 0.777 | 1.472 | 0.162 | 1.374 | 1.306 | −0.524 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Exploratory partition | 1.223 | 0.787 | 0.775 | 1.365 | 0.162 | 1.382 | 1.313 | −0.367 |


### Table S1.4. PAD-UFES-20: Δ<sub>train</sub> and Δ<sub>images</sub> estimates

Averages over the ten patient-level partitions (95% CI).

| Encoder, pooling | Δ<sub>images</sub> | Δ<sub>train</sub> |
|---|---|---|
| DINOv2, max (primary) | −0.010 (−0.024 to −0.001) | 0.013 (−0.011 to 0.038) |
| DINOv2, mean | −0.005 (−0.018 to 0.010) | −0.002 (−0.030 to 0.025) |
| CLIP, max | −0.002 (−0.007 to 0.001) | −0.012 (−0.040 to 0.015) |
| CLIP, mean | 0.003 (−0.011 to 0.019) | −0.007 (−0.036 to 0.022) |
| ConvNeXt, max | −0.001 (−0.004 to 0.001) | −0.011 (−0.033 to 0.012) |
| ConvNeXt, mean | 0.003 (−0.010 to 0.018) | −0.013 (−0.037 to 0.011) |


### Table S2. Mechanism broken down by negative diagnosis: every feature set and pooling

Scores are Arm A patient scores averaged across the ten patient-level partitions. Diagnosis of a negative patient is the most frequent benign diagnosis across their images (ties: lexicographically smallest). AUROC and mean-score contrasts carry four decimal places. The earlier pipeline is supplementary. That pipeline had been used before the protocol on the previously used partition, and its results on the ten new partitions came after protocol lock.

| Feature set | Pooling | Negative diagnosis | n removed | n retained | AUROC positives vs removed | AUROC positives vs retained | AUROC contrast | Mean score removed | Mean score retained | Mean-score contrast |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | ACK | 339 | 93 | 0.936 | 0.759 | 0.1775 | 0.230 | 0.521 | −0.2904 |
| DINOv2-B/14 reference | Max | NEV | 131 | 35 | 0.947 | 0.922 | 0.0250 | 0.209 | 0.262 | −0.0530 |
| DINOv2-B/14 reference | Max | SEK | 120 | 12 | 0.929 | 0.891 | 0.0383 | 0.245 | 0.323 | −0.0778 |
| DINOv2-B/14 reference | Mean | ACK | 339 | 93 | 0.925 | 0.749 | 0.1757 | 0.207 | 0.446 | −0.2390 |
| DINOv2-B/14 reference | Mean | NEV | 131 | 35 | 0.939 | 0.905 | 0.0345 | 0.186 | 0.233 | −0.0469 |
| DINOv2-B/14 reference | Mean | SEK | 120 | 12 | 0.922 | 0.847 | 0.0749 | 0.217 | 0.316 | −0.0990 |
| CLIP ViT-B/16 | Max | ACK | 339 | 93 | 0.944 | 0.757 | 0.1861 | 0.214 | 0.550 | −0.3361 |
| CLIP ViT-B/16 | Max | NEV | 131 | 35 | 0.952 | 0.897 | 0.0555 | 0.195 | 0.305 | −0.1099 |
| CLIP ViT-B/16 | Max | SEK | 120 | 12 | 0.955 | 0.849 | 0.1055 | 0.189 | 0.372 | −0.1832 |
| CLIP ViT-B/16 | Mean | ACK | 339 | 93 | 0.932 | 0.748 | 0.1845 | 0.193 | 0.471 | −0.2783 |
| CLIP ViT-B/16 | Mean | NEV | 131 | 35 | 0.944 | 0.876 | 0.0678 | 0.175 | 0.270 | −0.0949 |
| CLIP ViT-B/16 | Mean | SEK | 120 | 12 | 0.946 | 0.829 | 0.1166 | 0.168 | 0.335 | −0.1668 |
| ConvNeXt-Base | Max | ACK | 339 | 93 | 0.938 | 0.748 | 0.1907 | 0.210 | 0.541 | −0.3313 |
| ConvNeXt-Base | Max | NEV | 131 | 35 | 0.951 | 0.896 | 0.0550 | 0.195 | 0.312 | −0.1171 |
| ConvNeXt-Base | Max | SEK | 120 | 12 | 0.950 | 0.896 | 0.0546 | 0.181 | 0.303 | −0.1225 |
| ConvNeXt-Base | Mean | ACK | 339 | 93 | 0.930 | 0.731 | 0.1985 | 0.192 | 0.474 | −0.2820 |
| ConvNeXt-Base | Mean | NEV | 131 | 35 | 0.941 | 0.875 | 0.0652 | 0.180 | 0.272 | −0.0917 |
| ConvNeXt-Base | Mean | SEK | 120 | 12 | 0.939 | 0.858 | 0.0814 | 0.168 | 0.297 | −0.1284 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | ACK | 339 | 93 | 0.917 | 0.733 | 0.1837 | 0.255 | 0.537 | −0.2818 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | NEV | 131 | 35 | 0.928 | 0.888 | 0.0400 | 0.235 | 0.296 | −0.0606 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | SEK | 120 | 12 | 0.901 | 0.859 | 0.0417 | 0.294 | 0.341 | −0.0474 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | ACK | 339 | 93 | 0.904 | 0.719 | 0.1847 | 0.232 | 0.469 | −0.2373 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | NEV | 131 | 35 | 0.921 | 0.877 | 0.0440 | 0.211 | 0.265 | −0.0543 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | SEK | 120 | 12 | 0.889 | 0.819 | 0.0705 | 0.263 | 0.334 | −0.0701 |


### Table S3.1. Negative patients and their images: removed versus kept

Descriptive only. A negative patient has at least one image and no malignant diagnosis.

| Negative-patient group | Patients | Images |
|---|---|---|
| Retained (kept) negative patients | 140 | 220 |
| Removed negative patients | 590 | 820 |
| All negative patients | 730 | 1040 |


### Table S3.2. Age bands of negative patients: removed versus kept

'inconsistent' age means the value varies across a patient's images; ages are patient-level and percentages use three decimal places.

| Age band | Kept n | Removed n | All negatives n | Kept % | Removed % | All negatives % |
|---|---|---|---|---|---|---|
| Total (denominator) | 140 | 590 | 730 | 100.000 | 100.000 | 100.000 |
| <40 | 30 | 110 | 140 | 21.429 | 18.644 | 19.178 |
| 40-49 | 7 | 87 | 94 | 5.000 | 14.746 | 12.877 |
| 50-59 | 24 | 126 | 150 | 17.143 | 21.356 | 20.548 |
| 60-69 | 34 | 133 | 167 | 24.286 | 22.542 | 22.877 |
| 70-79 | 29 | 89 | 118 | 20.714 | 15.085 | 16.164 |
| >=80 | 8 | 29 | 37 | 5.714 | 4.915 | 5.068 |
| inconsistent | 8 | 16 | 24 | 5.714 | 2.712 | 3.288 |
| missing/invalid | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |


### Table S3.3. Fitzpatrick skin type of negative patients: removed versus kept

'unknown' denotes blank or unparseable entries; 'inconsistent' denotes mapped values differing across a patient's images; type is patient-level, with numeric codes 1 to 6 mapping to I to VI.

| Skin type (Fitzpatrick) | Kept n | Removed n | All negatives n | Kept % | Removed % | All negatives % |
|---|---|---|---|---|---|---|
| Total (denominator) | 140 | 590 | 730 | 100.000 | 100.000 | 100.000 |
| I | 6 | 1 | 7 | 4.286 | 0.169 | 0.959 |
| II | 70 | 5 | 75 | 50.000 | 0.847 | 10.274 |
| III | 44 | 5 | 49 | 31.429 | 0.847 | 6.712 |
| IV | 15 | 0 | 15 | 10.714 | 0.000 | 2.055 |
| V | 4 | 0 | 4 | 2.857 | 0.000 | 0.548 |
| VI | 1 | 0 | 1 | 0.714 | 0.000 | 0.137 |
| inconsistent | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| unknown | 0 | 579 | 579 | 0.000 | 98.136 | 79.315 |


### Table S3.4. Anatomical region of images belonging to negative patients: removed versus kept

Counts at image level over all images of negative patients in each group; percentages use three decimal places.

| Region (image-level) | Kept images | Removed images | All negatives images | Kept % | Removed % | All negatives % |
|---|---|---|---|---|---|---|
| Total (denominator) | 220 | 820 | 1040 | 100.000 | 100.000 | 100.000 |
| ABDOMEN | 10 | 20 | 30 | 4.545 | 2.439 | 2.885 |
| ARM | 23 | 82 | 105 | 10.455 | 10.000 | 10.096 |
| BACK | 24 | 83 | 107 | 10.909 | 10.122 | 10.288 |
| CHEST | 25 | 87 | 112 | 11.364 | 10.610 | 10.769 |
| EAR | 3 | 15 | 18 | 1.364 | 1.829 | 1.731 |
| FACE | 42 | 202 | 244 | 19.091 | 24.634 | 23.462 |
| FOOT | 6 | 2 | 8 | 2.727 | 0.244 | 0.769 |
| FOREARM | 36 | 200 | 236 | 16.364 | 24.390 | 22.692 |
| HAND | 17 | 54 | 71 | 7.727 | 6.585 | 6.827 |
| LIP | 2 | 3 | 5 | 0.909 | 0.366 | 0.481 |
| NECK | 9 | 20 | 29 | 4.091 | 2.439 | 2.788 |
| NOSE | 6 | 17 | 23 | 2.727 | 2.073 | 2.212 |
| SCALP | 2 | 13 | 15 | 0.909 | 1.585 | 1.442 |
| THIGH | 15 | 22 | 37 | 6.818 | 2.683 | 3.558 |


### Table S3.5. Per-patient image counts: removed versus kept

Patient-level image counts (every image of the patient included).

| Images per patient | Kept n | Removed n | All negatives n | Kept % | Removed % | All negatives % |
|---|---|---|---|---|---|---|
| Total (denominator) | 140 | 590 | 730 | 100.000 | 100.000 | 100.000 |
| 1 | 90 | 438 | 528 | 64.286 | 74.237 | 72.329 |
| 2 | 28 | 100 | 128 | 20.000 | 16.949 | 17.534 |
| 3 | 16 | 35 | 51 | 11.429 | 5.932 | 6.986 |
| 4 | 4 | 11 | 15 | 2.857 | 1.864 | 2.055 |
| 5-9 | 2 | 6 | 8 | 1.429 | 1.017 | 1.096 |
| >=10 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |


### Table S3.6. Summary statistics of images per patient

Exact minimum, median, mean and maximum per patient; image-level totals.

| Negative-patient group | Patients | Images | Biopsied images | Non-biopsied images | Min | Median | Mean | Max |
|---|---|---|---|---|---|---|---|---|
| Retained (kept) negative patients | 140 | 220 | 185 | 35 | 1 | 1.000 | 1.571 | 5 |
| Removed negative patients | 590 | 820 | 0 | 820 | 1 | 1.000 | 1.390 | 7 |
| All negative patients | 730 | 1040 | 185 | 855 | 1 | 1.000 | 1.425 | 7 |


### Table S3.7. Width, height and area of per-patient images

Header dimensions of every image from negative patients in each group; mean and median use three decimals.

| Dimension | Negative-patient group | Images | Min | Median | Mean | Max |
|---|---|---|---|---|---|---|
| Width (px) | Retained (kept) negative patients | 220 | 147.000 | 750.500 | 851.050 | 2608.000 |
| Width (px) | Removed negative patients | 820 | 172.000 | 754.000 | 961.227 | 3474.000 |
| Width (px) | All negative patients | 1040 | 147.000 | 751.000 | 937.920 | 3474.000 |
| Height (px) | Retained (kept) negative patients | 220 | 147.000 | 750.500 | 851.091 | 2608.000 |
| Height (px) | Removed negative patients | 820 | 172.000 | 753.500 | 960.893 | 3476.000 |
| Height (px) | All negative patients | 1040 | 147.000 | 751.000 | 937.665 | 3476.000 |
| Area (px^2) | Retained (kept) negative patients | 220 | 21609.000 | 563250.000 | 950360.068 | 6801664.000 |
| Area (px^2) | Removed negative patients | 820 | 29584.000 | 568140.500 | 1268257.229 | 12075624.000 |
| Area (px^2) | All negative patients | 1040 | 21609.000 | 564000.500 | 1201009.753 | 12075624.000 |


### Table S3.8. Distinct image sizes per patient: removed versus kept

All the patient's images sharing one width and height counts as a single image size; more than one size occurring counts as mixed.

| Negative-patient group | Patients | One image size n | One image size % | Mixed image sizes n | Mixed image sizes % | Distinct sizes min | Distinct sizes median | Distinct sizes mean | Distinct sizes max |
|---|---|---|---|---|---|---|---|---|---|
| Retained (kept) negative patients | 140 | 94 | 67.143 | 46 | 32.857 | 1 | 1.000 | 1.529 | 5 |
| Removed negative patients | 590 | 448 | 75.932 | 142 | 24.068 | 1 | 1.000 | 1.341 | 6 |
| All negative patients | 730 | 542 | 74.247 | 188 | 25.753 | 1 | 1.000 | 1.377 | 6 |


### Table S3.9. Most common image sizes in each group

The top three (width, height) image sizes in each group.

| Rank | Negative-patient group | Width | Height | Images | % of group images |
|---|---|---|---|---|---|
| Top 1 | Retained (kept) negative patients | 1242 | 1242 | 5 | 2.273 |
| Top 2 | Retained (kept) negative patients | 750 | 750 | 5 | 2.273 |
| Top 3 | Retained (kept) negative patients | 2608 | 2608 | 3 | 1.364 |
| Top 1 | Removed negative patients | 750 | 750 | 36 | 4.390 |
| Top 2 | Removed negative patients | 640 | 640 | 34 | 4.146 |
| Top 3 | Removed negative patients | 1125 | 1125 | 7 | 0.854 |
| Top 1 | All negative patients | 750 | 750 | 41 | 3.942 |
| Top 2 | All negative patients | 640 | 640 | 35 | 3.365 |
| Top 3 | All negative patients | 1125 | 1125 | 8 | 0.769 |


### Table S3.10. Camera or device metadata fields present in images

Neither device nor camera fields occur in the metadata table.

| Device or camera metadata item | Count |
|---|---|
| Metadata columns checked | 26 |
| Device or camera fields matched | 0 |


### Table S3.11. Negative-patient diagnoses: removed versus kept

Fraction of negative patients with at least one image of each diagnosis. Because a patient can have several diagnoses, columns may exceed 100% in sum. Table S2 instead counts each patient once, by most frequent diagnosis. Seborrhoeic keratosis appears in 21.8% of all negative patients.

| Diagnosis | Retained (kept), n = 140, % | Removed, n = 590, % |
|---|---|---|
| Actinic keratosis | 66.4 | 58.3 |
| Naevus | 26.4 | 23.2 |
| Seborrhoeic keratosis | 10.0 | 24.6 |


### Table S4.1. Duplicate sensitivity analyses: all 36 cells

Data collapsed for duplicates and group-aware folds at pHash Hamming thresholds 6, 8 and 10, covering both pooling rules and all three protocol encoders on one patient-level partition (point estimates only; a single-partition cell has no defined confidence interval).

| Analysis | Feature set | pHash threshold | Pooling | AUROC A | AUROC A-restricted | AUROC B | AUROC C | Δ<sub>select</sub> | Δ<sub>images</sub> | Δ<sub>train</sub> | Patients after | Patients dropped | Images after | Images dropped | Positive-to-negative label changes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Group-aware folds | DINOv2-B/14 reference | 6 | Max | 0.912 | 0.807 | 0.818 | 0.819 | 0.1056 | −0.0115 | −0.0003 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | DINOv2-B/14 reference | 6 | Mean | 0.903 | 0.796 | 0.801 | 0.808 | 0.1064 | −0.0051 | −0.0061 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | DINOv2-B/14 reference | 8 | Max | 0.912 | 0.808 | 0.819 | 0.802 | 0.1040 | −0.0109 | 0.0172 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | DINOv2-B/14 reference | 8 | Mean | 0.903 | 0.797 | 0.802 | 0.808 | 0.1055 | −0.0053 | −0.0055 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | DINOv2-B/14 reference | 10 | Max | 0.913 | 0.810 | 0.820 | 0.794 | 0.1032 | −0.0105 | 0.0262 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | DINOv2-B/14 reference | 10 | Mean | 0.903 | 0.797 | 0.804 | 0.777 | 0.1054 | −0.0062 | 0.0263 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 6 | Max | 0.918 | 0.795 | 0.796 | 0.804 | 0.1231 | −0.0017 | −0.0077 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 6 | Mean | 0.907 | 0.782 | 0.777 | 0.783 | 0.1253 | 0.0045 | −0.0058 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 8 | Max | 0.918 | 0.794 | 0.796 | 0.805 | 0.1236 | −0.0019 | −0.0094 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 8 | Mean | 0.907 | 0.782 | 0.778 | 0.785 | 0.1248 | 0.0043 | −0.0075 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 10 | Max | 0.918 | 0.795 | 0.797 | 0.806 | 0.1232 | −0.0020 | −0.0089 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | CLIP ViT-B/16 | 10 | Mean | 0.907 | 0.781 | 0.778 | 0.787 | 0.1254 | 0.0033 | −0.0089 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 6 | Max | 0.916 | 0.799 | 0.800 | 0.815 | 0.1175 | −0.0010 | −0.0150 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 6 | Mean | 0.905 | 0.782 | 0.777 | 0.794 | 0.1236 | 0.0043 | −0.0167 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 8 | Max | 0.916 | 0.798 | 0.799 | 0.812 | 0.1174 | −0.0010 | −0.0133 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 8 | Mean | 0.905 | 0.781 | 0.777 | 0.793 | 0.1238 | 0.0039 | −0.0158 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 10 | Max | 0.916 | 0.800 | 0.801 | 0.812 | 0.1158 | −0.0013 | −0.0108 | 1373 | 0 | 2298 | 0 | 0 |
| Group-aware folds | ConvNeXt-Base | 10 | Mean | 0.901 | 0.781 | 0.777 | 0.780 | 0.1198 | 0.0045 | −0.0026 | 1373 | 0 | 2298 | 0 | 0 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 6 | Max | 0.911 | 0.800 | 0.811 | 0.802 | 0.1109 | −0.0115 | 0.0095 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 6 | Mean | 0.901 | 0.789 | 0.796 | 0.801 | 0.1114 | −0.0065 | −0.0053 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 8 | Max | 0.910 | 0.797 | 0.809 | 0.786 | 0.1127 | −0.0115 | 0.0230 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 8 | Mean | 0.899 | 0.786 | 0.793 | 0.799 | 0.1130 | −0.0069 | −0.0054 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 10 | Max | 0.907 | 0.789 | 0.801 | 0.777 | 0.1183 | −0.0117 | 0.0243 | 1333 | 40 | 2187 | 111 | 3 |
| Duplicate-collapsed data | DINOv2-B/14 reference | 10 | Mean | 0.896 | 0.777 | 0.784 | 0.762 | 0.1197 | −0.0075 | 0.0217 | 1333 | 40 | 2187 | 111 | 3 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 6 | Max | 0.917 | 0.787 | 0.789 | 0.795 | 0.1296 | −0.0021 | −0.0056 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 6 | Mean | 0.905 | 0.774 | 0.771 | 0.775 | 0.1309 | 0.0034 | −0.0040 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 8 | Max | 0.915 | 0.784 | 0.786 | 0.793 | 0.1315 | −0.0022 | −0.0063 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 8 | Mean | 0.904 | 0.771 | 0.769 | 0.773 | 0.1328 | 0.0026 | −0.0044 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 10 | Max | 0.916 | 0.780 | 0.782 | 0.787 | 0.1365 | −0.0024 | −0.0054 | 1333 | 40 | 2187 | 111 | 3 |
| Duplicate-collapsed data | CLIP ViT-B/16 | 10 | Mean | 0.904 | 0.767 | 0.764 | 0.766 | 0.1377 | 0.0029 | −0.0020 | 1333 | 40 | 2187 | 111 | 3 |
| Duplicate-collapsed data | ConvNeXt-Base | 6 | Max | 0.915 | 0.792 | 0.793 | 0.808 | 0.1225 | −0.0010 | −0.0148 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | ConvNeXt-Base | 6 | Mean | 0.904 | 0.774 | 0.770 | 0.771 | 0.1297 | 0.0040 | −0.0008 | 1371 | 2 | 2275 | 23 | 1 |
| Duplicate-collapsed data | ConvNeXt-Base | 8 | Max | 0.914 | 0.790 | 0.791 | 0.806 | 0.1240 | −0.0010 | −0.0148 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | ConvNeXt-Base | 8 | Mean | 0.902 | 0.768 | 0.767 | 0.786 | 0.1339 | 0.0007 | −0.0186 | 1364 | 9 | 2256 | 42 | 1 |
| Duplicate-collapsed data | ConvNeXt-Base | 10 | Max | 0.909 | 0.773 | 0.776 | 0.797 | 0.1362 | −0.0029 | −0.0208 | 1333 | 40 | 2187 | 111 | 3 |
| Duplicate-collapsed data | ConvNeXt-Base | 10 | Mean | 0.897 | 0.749 | 0.754 | 0.776 | 0.1473 | −0.0044 | −0.0223 | 1333 | 40 | 2187 | 111 | 3 |


### Table S4.2. Post-protocol analysis: inner folds grouped for duplicate sensitivity analyses

All group-aware duplicate sensitivity cells were rerun with inner cross-validation folds also grouped by duplicate component (thresholds 8 and 10 only; threshold 6 was not rerun). Change = value with grouped inner folds minus original; gaps use four decimal places.

| Feature set | pHash threshold | Pooling | Δ<sub>select</sub>, original | Δ<sub>select</sub>, grouped inner folds | Change | Δ<sub>train</sub>, original | Δ<sub>train</sub>, grouped inner folds | Change |
|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | 8 | Max | 0.1040 | 0.1040 | 0.0000 | 0.0172 | 0.0047 | −0.0125 |
| DINOv2-B/14 reference | 8 | Mean | 0.1055 | 0.1055 | 0.0000 | −0.0055 | −0.0009 | 0.0046 |
| DINOv2-B/14 reference | 10 | Max | 0.1032 | 0.1032 | 0.0000 | 0.0262 | 0.0030 | −0.0232 |
| DINOv2-B/14 reference | 10 | Mean | 0.1054 | 0.1054 | 0.0000 | 0.0263 | −0.0032 | −0.0295 |
| CLIP ViT-B/16 | 8 | Max | 0.1236 | 0.1236 | 0.0000 | −0.0094 | −0.0094 | 0.0000 |
| CLIP ViT-B/16 | 8 | Mean | 0.1248 | 0.1248 | 0.0000 | −0.0075 | −0.0075 | 0.0000 |
| CLIP ViT-B/16 | 10 | Max | 0.1232 | 0.1232 | 0.0000 | −0.0089 | −0.0089 | 0.0000 |
| CLIP ViT-B/16 | 10 | Mean | 0.1254 | 0.1254 | 0.0000 | −0.0089 | −0.0089 | 0.0000 |
| ConvNeXt-Base | 8 | Max | 0.1174 | 0.1174 | 0.0000 | −0.0133 | −0.0133 | 0.0000 |
| ConvNeXt-Base | 8 | Mean | 0.1238 | 0.1238 | 0.0000 | −0.0158 | −0.0158 | 0.0000 |
| ConvNeXt-Base | 10 | Max | 0.1158 | 0.1196 | 0.0038 | −0.0108 | −0.0183 | −0.0075 |
| ConvNeXt-Base | 10 | Mean | 0.1198 | 0.1228 | 0.0029 | −0.0026 | −0.0066 | −0.0040 |


### Table S4.3. Post-protocol analysis: duplicate-collapse audit counts

Aggregate counts alone (group sizes and label-flip totals; no patient, lesion or image identifiers). Collapse groups are connected components formed from exact duplicates plus pHash pairs at each threshold.

| pHash threshold | Collapse groups | Largest component (images) | Patients before | Patients after | Patients dropped | Images before | Images after | Images dropped | Positive-to-negative label changes | Negative-to-positive label changes | Positive patients after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 17 | 7 | 1373 | 1371 | 2 | 2298 | 2275 | 23 | 1 | 0 | 642 |
| 8 | 26 | 11 | 1373 | 1364 | 9 | 2298 | 2256 | 42 | 1 | 0 | 641 |
| 10 | 40 | 40 | 1373 | 1333 | 40 | 2298 | 2187 | 111 | 3 | 0 | 631 |


### Table S5.1. Encoder weights, revisions, identifiers, output dimension, preprocessing and licence

Values were read from the four feature-extraction manifests. Preprocessing summarises the processor configuration recorded in each manifest. The earlier pipeline is supplementary. It had been used on the previously used partition before the protocol, and its results on the ten new partitions came after protocol lock.

| Feature set | Model identifier | Revision | Weight sha256 | Output dimension | Pooling / output | Preprocessing | Licence |
|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | facebook/dinov2-base | f9e44c814b77203eaa57a6bdbbd535f21ede1415 | d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841 | 768 | cls_pooler_output | Shortest-edge resize 256, 224x224 centre crop, RGB, rescale to [0, 1], mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); CLS pooler output. | apache-2.0 |
| CLIP ViT-B/16 | openai/clip-vit-base-patch16 | 57c216476eefef5ab752ec549e440a49ae4ae5f3 | ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0 | 768 | pooler_output | Shortest-edge resize 224, 224x224 centre crop, RGB, rescale to [0, 1], mean (0.48145466, 0.4578275, 0.40821073), std (0.26862954, 0.26130258, 0.27577711); pooler output. | MIT |
| ConvNeXt-Base | timm/convnext_base.fb_in22k_ft_in1k | 67758fcbcf9f007ec7630bf8636b74a8f24e52a0 | 4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381 | 1024 | global average pool then flatten; pre-classifier (pre_logits=True) | timm transform: resize 256 bicubic, centre crop 224x224, tensor, mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); global average pool then flatten (pre-classifier, pre_logits). | apache-2.0 |
| DINOv2-B/14 earlier pipeline (supplementary) | dinov2_vitb14 | 7764ea0f912e53c92e82eb78a2a1631e92725fc8 | 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73 | 768 | global mean over 16x16=256 patch tokens (axis=0) | PIL resize to 224x224 (squash), scale to [0, 1], mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); global mean over 16x16 patch tokens. | Apache-2.0 |


### Table S5.2. Software versions recorded per manifest

Versions of Python and libraries recorded in each manifest.

| Feature set | Software versions recorded in the manifest |
|---|---|
| DINOv2-B/14 reference | huggingface_hub 1.33.0; numpy 2.1.3; pillow 13.0.0; python 3.13.16; torch 2.11.0+cu130; transformers 5.20.2 |
| CLIP ViT-B/16 | huggingface_hub 1.33.0; numpy 2.1.3; pillow 13.0.0; python 3.13.16; torch 2.11.0+cu130; transformers 5.20.2 |
| ConvNeXt-Base | huggingface_hub 1.33.0; kaggle 2.2.5; numpy 2.4.6; pillow 13.0.0; python 3.13.18; safetensors 0.8.0; timm 1.0.32; torch 2.14.1+cu130; torchvision 0.29.1+cu130 |
| DINOv2-B/14 earlier pipeline (supplementary) | Not recorded in the manifest. |


### Table S5.3. Components without rechecking

The main paper describes the rechecking of main estimates and intervals. The components listed here were not recomputed separately.

| Dataset | Not rechecked |
|---|---|
| PAD-UFES-20 | Model fitting and feature extraction |
| PAD-UFES-20 | Results on the partition used before the protocol (Table S1.1) |
| PAD-UFES-20 | Near-duplicate analyses (Table S4) |
| PAD-UFES-20 | AUPRC and calibration (Tables S1.3 and S7) |
| PAD-UFES-20 | Sensitivity and specificity of Arms B and C (Table S7) |
| PAD-UFES-20 | Descriptive counts of negative patients (Table S3) |
| PAD-UFES-20 | Intervals for Δ<sub>images</sub> and Δ<sub>train</sub> in the five non-primary rows of Table S1.4 |
| ISIC 2020 | Model fitting; feature extraction was repeated for 100 images only |
| ISIC 2020 | Single-source results (Table S12.9a), except 15 primary estimates, checked without their intervals |


### Table S6. Frozen-protocol departures: entries 1 to 21

The labels 'master-reviewer', 'reviewer', 'external reviewer' and 'worker' denote AI agents, not people, in this table. Wording is reproduced from the deviations record, with internal task identifiers and file paths omitted (no other change).

| # | Date (UTC) | Change | Reason | Results seen when decided? | Protocol version |
|---|---|---|---|---|---|
| 1 | 2026-12-20T16:51:06Z | §4.2 item 6: the sensitivity threshold changes from the "10th percentile" of training-fold negatives' inner-CV out-of-fold scores to the **90th percentile**. The rest of the rule is unchanged. | Error in the frozen text. The stated target is specificity 0.90, and with "score ≥ threshold" a 10th-percentile threshold gives specificity ≈ 0.10, which contradicts it. Found by the master-reviewer (achieved specificity 0.08–0.11 in every arm) before any reporting. | Yes, for the sensitivity values from the first grid run (the three DINOv2 robustness runs): they were meaningless numbers, and the change follows from the internal contradiction, not from them. The Δ<sub>select</sub> results were also seen; the metric change does not affect them. | 1.0 |
| 2 | 2026-12-20T16:51:06Z | The robustness grid's DINOv2 arms (three robustness runs) used the pre-existing earlier-pipeline feature file: a 224×224 squash resize and the mean of patch tokens. §4.2 item 2 requires each encoder's reference preprocessing. **Resolution:** DINOv2 is re-extracted with reference preprocessing (HF processor: shortest-edge resize then 224 centre crop, ImageNet normalisation, CLS pooled embedding), and those features are the primary analysis, as the frozen text says. Grid results on the earlier-pipeline features are kept and reported as a supplementary "seen-pipeline" analysis. | Conformance with the frozen text. The earlier-pipeline features predate the protocol. | Yes: grid results on the earlier-pipeline features (mean Δ<sub>select</sub> 0.108, DINOv2 max) had been seen. The choice follows the frozen text, whichever way the new result comes out. | 1.0 |
| 3 | 2026-12-20T16:51:06Z | The mirror-provenance audit (§2/§9) finished after the freeze (Kaggle run 13:51Z): 2298/2298 images byte-identical to the official Mendeley archive. The §2/§9 "not yet done" wording is stale. | Timing note only. §9 allowed the result to be reported either way. | n/a (no analysis effect) | 1.0 |
| 4 | 2026-12-20T19:59:14Z | §4.2 item 5 clarifications as implemented. (i) "Lowest img_id" means the lowest by verbatim Python string order of img_id. (ii) In group-aware folds, "min patient_id" uses string order. (iii) Collapse groups are the union of exact (sha256) duplicates and pHash ≤ T groups. | The frozen text did not define the ordering or the union. At T=10, 22 of 40 groups have a different representative under string order than under the lowest-data-row rule, so the definition matters. | Not verified. The worker fixed the rule in code, and the master-reviewer could not confirm it was chosen before the cell results existed. Disclosed as such. Effect: only the duplicate sensitivity cells (Δ<sub>select</sub> range 0.103–0.147). | 1.0 |
| 5 | 2026-12-20T19:59:14Z | §4.2 CI clarification. The bootstrap index is drawn over patient_ids sorted ascending as strings, with one rng.integers(0,1373,1373) call per draw (numpy default_rng(20261220)). | The frozen text did not define patient order, which affects CI endpoints only bit for bit. | No (an implementation detail; it cannot be tuned toward a result without rerunning, and it was not). | 1.0 |
| 6 | 2026-12-20T19:59:14Z | The primary reruns supersede the round-1 grid for all reporting. Round-1 outputs are kept as an audit trail. The earlier-pipeline results and the exploratory partition keep the SEEN label. | Record of supersession. | n/a | 1.0 |
| 7 | 2026-12-21T11:14:27Z | §TRIPOD+AI reporting items (the protocol) planned descriptive subgroup results by Fitzpatrick type and anatomical region. They were not produced in the primary and secondary analyses, and earlier drafts did not disclose the omission. They will now be produced (post-protocol analysis), descriptive only, with no inference. | Omission found by the external hostile review B5. | Yes: all primary and secondary results had been seen. Descriptive only; no change to any estimand. | v1.0 |
| 8 | 2026-12-21T11:14:27Z | Post-protocol analyses added at the external reviewer's request, all labelled POST-PROTOCOL and kept separate from the pre-specified results: (a) Arm C (trained on biopsied patients only) scored on all patients, giving AUROC(C, all) − AUROC(C, biopsied) with the same bootstrap; (b) a probe of whether biopsy pathway is predictable among negatives from image embeddings, image size and anatomical region; (c) fixed-threshold sensitivity/specificity (Arm A cutoff applied to A-restricted) and reported thresholds; (d) group-aware duplicate sensitivity rerun with inner CV folds also grouped (post-protocol analysis tasks). | Hostile review B1, M2, M8: separating spectrum effect from acquisition-pathway shortcuts, explaining the Table 3 operating point, and fixing inner-fold leakage. | Yes: all results had been seen. Outcomes will be reported whichever way they fall, including if (a) shrinks the gap. | v1.0 |
| 9 | 2026-12-29T06:16:24Z | Post-protocol additions, written before they run (a post-protocol analysis task): (a) the like-for-like Arm C gap, AUROC(C, all images, 1,373 patients) − AUROC(C, all images, the 783), becomes the main Arm C comparison, next to the form named in row 8(a); a paired CI is added for Δ<sub>select</sub><sup>A</sup> minus this gap. (b) A **size-matched training control, Arm S**: identical to Arm C's training set except that the biopsied-negative patients are replaced by the same number of negative patients drawn at random from all negative training patients (20 draws per partition). It separates "fewer negatives in training" from "which negatives in training". Reading fixed now: if Δ<sup>S</sup> − Δ<sup>C</sup> has a 95% CI above 0, which negatives are trained on matters beyond their number; if Δ<sup>A</sup> − Δ<sup>S</sup> has a CI above 0, their number (or the added images) also matters; if a CI includes 0, that part is reported as not shown. All six encoder × pooling cells are reported. | The verified Arm C result (gap 0.102 for Arm A, 0.033 like-for-like for Arm C) cannot be interpreted while Arm C also has about five times fewer negatives. The form in row 8(a) also changed which images were scored. | Yes: all earlier results had been seen. No Arm S result had been seen. | v1.0 |
| 10 | 2026-12-29T06:16:24Z | Skin-type and body-site subgroup AUROCs are published only for cells with at least 10 positive and 10 negative patients. Smaller cells are listed by count only. | Very small cells (for example 4 vs 4) are uninformative and raise re-identification concerns. | Yes, the subgroup values had been seen. Affects display only. | v1.0 |
| 11 | 2026-12-29T06:19:32Z | The abstract quotes the primary result and also the post-protocol Arm C gap. The protocol §4.2 says the abstract quotes the primary only. | The primary alone would mislead: the gap is much smaller for a model trained on biopsied patients. | Yes. Reporting only. | v1.0 |
| 12 | 2026-12-29T09:47:48Z | Arm S used 10 random draws per partition, not the 20 planned in row 9. | The timing rule in the task file (written before the run): if the full run would exceed 2 h, cut to 10 draws in all cells before any AUROC is looked at. | No, by the rule's design; confirmed by the master review: timing only, no AUROC printed or saved before the cut. The two runs took 2.86 h against a 2.5 h task budget. | v1.0 |
| 13 | 2026-12-29T10:42:09Z | Patient-level model scores, with the dataset's public patient identifiers but no images, were saved outside the cloud machines so that results could be rechecked. The protocol §2 and §6 say that only aggregate outputs come back. | Found by the final AI council review. The rechecks needed the saved scores. The scores are not published. | Yes. Saving began with the corrected runs of 2026-12-20 (row 6), after the first grid had been seen. No effect on any estimate. | v1.0 |
| 14 | 2026-12-29T10:42:09Z | Reporting changes. (i) The abstract also quotes the post-protocol Arm S gap and the S minus C difference (extends row 11). (ii) The protocol §4.2 promised the full grid as a table and a forest plot; it is given as tables only (S1, S7), with AUPRC summarised over the ten partitions, and the figures show selected comparisons. | (i) Arm S is needed to interpret Arm C. (ii) A plot of every cell adds nothing to the tables. | Yes. Reporting only. | v1.0 |
| 15 | 2026-12-29T10:42:09Z | Clarifies rows 6 to 8. Row 6: the superseded first grid did not follow the protocol (bootstrap of 2,000 draws per partition with seed 0, earlier-pipeline DINOv2 features, 1 of 18 duplicate cells), and its results (mean Δ<sub>select</sub> 0.108 for DINOv2 max) had been seen before the corrected runs. Rows 7 and 8: the "external" review was written by an AI model (Gemini 4 Neon) commissioned for this study, not by an outside person. "Master-reviewer", "reviewer" and "worker" throughout this log are AI agents. | The earlier wording could mislead a reader. Found by the final AI council review. | n/a (clarification) | v1.0 |
| 16 | 2026-12-29T15:45:20Z | Second dataset added: replication on ISIC 2020 under PROTOCOL-R1 (locked 2026-12-29T14:45:06Z) and its amendment 1 (15:24:17Z, same-count analysis). For ISIC 2020 only, the logistic models are fitted by a batched float64 L-BFGS solver with stricter convergence (up to 5,000 iterations, gradient tolerance 1e-10) in place of the PAD-UFES-20 solver (500 iterations). On one PAD-UFES-20 fold both chose the same penalty and gave identical patient AUROCs; at the two smallest penalties the original solver had not fully converged. | User request for another dataset; about 14 times more images made the original solver slow. | PAD-UFES-20 results: yes. ISIC 2020 results of this study: no. | R1 |
| 17 | 2026-12-29T16:55:09Z | Replaces the solver part of row 16. All ISIC 2020 models will be fitted with the same solver and settings as PAD-UFES-20 (L-BFGS-B, 500 iterations) on Kaggle CPU machines. The batched solver of row 16 is not used for any reported result. | A full-size rehearsal on synthetic data showed the original solver is faster on CPU, and one method for both datasets is cleaner. | ISIC 2020 results of this study: no. | R1 |
| 18 | 2026-12-30T00:49:34Z | ISIC 2020: gaps within each hospital added (Arms A, S, S-img, C, and S-img minus C), all six model combinations, with the same bootstrap. Descriptive; it changes no reading rule. | An independent check of the results found that the pooled same-source analysis gives hospitals different weights in the full and biopsied cohorts (Memorial Sloan Kettering 40% and 71% of pairs), and that the pattern differs between hospitals. The checker's point estimates for the primary model had been seen. | **Yes, all of them. Added after the results.** | R1 |
| 19 | 2026-12-30T01:00:35Z | ISIC 2020 reading rule, exact application. The locked text says a warning applies if a matched result loses its sign, or if its interval includes 0 where the plain one did not. The analysis code applied the first part only where the plain interval excluded 0. The paper applies the text as written. This adds source warnings for the Arm A gap with mean pooling (all three encoders) and count warnings for the Arm S gap of ConvNeXt with mean pooling. | Found by the separate recheck and the independent check. Overall readings are unchanged: both warnings already applied. | Yes. | R1 |
| 20 | 2026-12-30T01:18:14Z | Reporting clarifications for ISIC 2020. (i) The planned counts of chosen penalties at the ends of the penalty range were not saved, so they cannot be reported. (ii) As in row 13, patient-level scores without labels were kept outside the cloud machines for rechecking. (iii) The version 9 abstract no longer gives the PAD-UFES-20 S minus C difference mentioned in row 14. | Found by the AI council review of version 9. | Yes. Reporting only. | R1 |
| 21 | 2026-12-30T01:30:05Z | Corrects row 20 (i). The chosen penalties were saved, in the intermediate files; only the merged results left them out. They have now been counted: no fit in any arm or model chose the smallest or largest penalty. | Row 20 was written without checking the intermediate files. Found by two council reviewers. | Yes. Reporting only. | R1 |


### Table S7.1. AUROC and AUPRC by arm, showing every cell

The 32 cells (4 feature sets x 2 poolings x 4 arms) all appear, giving the minimum, maximum and mean across the ten patient-level partitions for pooled out-of-fold patient scores. Each arm's own cohort prevalence is the AUPRC baseline.

| Feature set | Pooling | Arm | AUROC mean | AUROC min | AUROC max | AUPRC mean | AUPRC min | AUPRC max | AUPRC prevalence baseline |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Arm A | 0.913 | 0.911 | 0.916 | 0.903 | 0.900 | 0.906 | 0.468 |
| DINOv2-B/14 reference | Max | Arm B | 0.821 | 0.815 | 0.828 | 0.951 | 0.950 | 0.954 | 0.821 |
| DINOv2-B/14 reference | Max | Arm C | 0.808 | 0.799 | 0.814 | 0.944 | 0.934 | 0.950 | 0.821 |
| DINOv2-B/14 reference | Max | Arm A-restricted | 0.811 | 0.806 | 0.818 | 0.948 | 0.946 | 0.951 | 0.821 |
| DINOv2-B/14 reference | Mean | Arm A | 0.902 | 0.900 | 0.905 | 0.885 | 0.881 | 0.887 | 0.468 |
| DINOv2-B/14 reference | Mean | Arm B | 0.801 | 0.794 | 0.807 | 0.945 | 0.943 | 0.948 | 0.821 |
| DINOv2-B/14 reference | Mean | Arm C | 0.803 | 0.792 | 0.814 | 0.942 | 0.929 | 0.948 | 0.821 |
| DINOv2-B/14 reference | Mean | Arm A-restricted | 0.797 | 0.790 | 0.803 | 0.944 | 0.942 | 0.947 | 0.821 |
| CLIP ViT-B/16 | Max | Arm A | 0.919 | 0.916 | 0.922 | 0.908 | 0.905 | 0.911 | 0.468 |
| CLIP ViT-B/16 | Max | Arm B | 0.802 | 0.793 | 0.810 | 0.943 | 0.941 | 0.945 | 0.821 |
| CLIP ViT-B/16 | Max | Arm C | 0.814 | 0.781 | 0.829 | 0.947 | 0.931 | 0.955 | 0.821 |
| CLIP ViT-B/16 | Max | Arm A-restricted | 0.800 | 0.790 | 0.809 | 0.942 | 0.940 | 0.945 | 0.821 |
| CLIP ViT-B/16 | Mean | Arm A | 0.909 | 0.905 | 0.911 | 0.891 | 0.886 | 0.893 | 0.468 |
| CLIP ViT-B/16 | Mean | Arm B | 0.784 | 0.771 | 0.790 | 0.935 | 0.931 | 0.938 | 0.821 |
| CLIP ViT-B/16 | Mean | Arm C | 0.791 | 0.775 | 0.806 | 0.936 | 0.927 | 0.945 | 0.821 |
| CLIP ViT-B/16 | Mean | Arm A-restricted | 0.787 | 0.775 | 0.793 | 0.935 | 0.932 | 0.938 | 0.821 |
| ConvNeXt-Base | Max | Arm A | 0.916 | 0.911 | 0.919 | 0.897 | 0.890 | 0.904 | 0.468 |
| ConvNeXt-Base | Max | Arm B | 0.799 | 0.792 | 0.806 | 0.943 | 0.940 | 0.945 | 0.821 |
| ConvNeXt-Base | Max | Arm C | 0.810 | 0.795 | 0.819 | 0.942 | 0.931 | 0.946 | 0.821 |
| ConvNeXt-Base | Max | Arm A-restricted | 0.797 | 0.789 | 0.806 | 0.942 | 0.939 | 0.945 | 0.821 |
| ConvNeXt-Base | Mean | Arm A | 0.904 | 0.898 | 0.907 | 0.874 | 0.862 | 0.881 | 0.468 |
| ConvNeXt-Base | Mean | Arm B | 0.775 | 0.766 | 0.784 | 0.930 | 0.922 | 0.934 | 0.821 |
| ConvNeXt-Base | Mean | Arm C | 0.788 | 0.783 | 0.794 | 0.933 | 0.929 | 0.936 | 0.821 |
| ConvNeXt-Base | Mean | Arm A-restricted | 0.778 | 0.769 | 0.781 | 0.931 | 0.925 | 0.935 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm A | 0.891 | 0.885 | 0.893 | 0.885 | 0.880 | 0.889 | 0.468 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm B | 0.791 | 0.786 | 0.799 | 0.944 | 0.942 | 0.947 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm C | 0.786 | 0.771 | 0.799 | 0.934 | 0.926 | 0.945 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm A-restricted | 0.783 | 0.777 | 0.791 | 0.942 | 0.939 | 0.945 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm A | 0.879 | 0.873 | 0.882 | 0.861 | 0.854 | 0.867 | 0.468 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm B | 0.768 | 0.760 | 0.777 | 0.933 | 0.930 | 0.938 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm C | 0.764 | 0.746 | 0.781 | 0.925 | 0.916 | 0.937 | 0.821 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm A-restricted | 0.767 | 0.759 | 0.775 | 0.934 | 0.930 | 0.938 | 0.821 |


### Table S7.2. By-arm calibration and operating point, every cell

Sensitivity at the 0.90 specificity target (90th-percentile threshold rule), achieved specificity, calibration slope (primary) and intercept (descriptive); mean, minimum and maximum across the ten patient-level partitions.

| Feature set | Pooling | Arm | Sens. at spec. 0.90 mean | min | max | Achieved spec. mean | min | max | Calibration slope mean | min | max | Calibration intercept mean | min | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Arm A | 0.732 | 0.720 | 0.748 | 0.901 | 0.889 | 0.910 | 1.169 | 1.151 | 1.191 | −0.262 | −0.299 | −0.232 |
| DINOv2-B/14 reference | Max | Arm B | 0.518 | 0.502 | 0.535 | 0.909 | 0.893 | 0.929 | 0.790 | 0.764 | 0.816 | 1.045 | 1.016 | 1.068 |
| DINOv2-B/14 reference | Max | Arm C | 0.513 | 0.487 | 0.532 | 0.898 | 0.879 | 0.914 | 1.365 | 1.132 | 1.661 | −0.566 | −0.971 | −0.258 |
| DINOv2-B/14 reference | Max | Arm A-restricted | 0.503 | 0.484 | 0.527 | 0.909 | 0.893 | 0.929 | 0.765 | 0.742 | 0.787 | 1.022 | 0.993 | 1.043 |
| DINOv2-B/14 reference | Mean | Arm A | 0.684 | 0.664 | 0.705 | 0.904 | 0.893 | 0.915 | 1.264 | 1.232 | 1.281 | 0.212 | 0.181 | 0.242 |
| DINOv2-B/14 reference | Mean | Arm B | 0.425 | 0.400 | 0.445 | 0.902 | 0.879 | 0.921 | 0.855 | 0.820 | 0.879 | 1.283 | 1.255 | 1.307 |
| DINOv2-B/14 reference | Mean | Arm C | 0.475 | 0.456 | 0.501 | 0.906 | 0.893 | 0.921 | 1.650 | 1.341 | 1.783 | −0.692 | −0.861 | −0.301 |
| DINOv2-B/14 reference | Mean | Arm A-restricted | 0.414 | 0.400 | 0.445 | 0.899 | 0.879 | 0.914 | 0.863 | 0.827 | 0.880 | 1.370 | 1.344 | 1.393 |
| CLIP ViT-B/16 | Max | Arm A | 0.778 | 0.762 | 0.784 | 0.904 | 0.895 | 0.914 | 1.146 | 1.104 | 1.172 | −0.287 | −0.303 | −0.276 |
| CLIP ViT-B/16 | Max | Arm B | 0.483 | 0.418 | 0.535 | 0.894 | 0.843 | 0.921 | 0.672 | 0.636 | 0.699 | 0.984 | 0.966 | 0.996 |
| CLIP ViT-B/16 | Max | Arm C | 0.494 | 0.471 | 0.521 | 0.899 | 0.871 | 0.929 | 1.420 | 1.088 | 1.556 | −0.630 | −0.795 | −0.216 |
| CLIP ViT-B/16 | Max | Arm A-restricted | 0.483 | 0.418 | 0.533 | 0.894 | 0.843 | 0.921 | 0.679 | 0.639 | 0.711 | 0.966 | 0.949 | 0.978 |
| CLIP ViT-B/16 | Mean | Arm A | 0.737 | 0.726 | 0.751 | 0.906 | 0.896 | 0.915 | 1.198 | 1.151 | 1.220 | 0.175 | 0.154 | 0.187 |
| CLIP ViT-B/16 | Mean | Arm B | 0.398 | 0.350 | 0.446 | 0.896 | 0.864 | 0.929 | 0.692 | 0.649 | 0.717 | 1.194 | 1.175 | 1.206 |
| CLIP ViT-B/16 | Mean | Arm C | 0.423 | 0.400 | 0.462 | 0.894 | 0.864 | 0.914 | 1.402 | 1.189 | 1.584 | −0.398 | −0.639 | −0.098 |
| CLIP ViT-B/16 | Mean | Arm A-restricted | 0.410 | 0.390 | 0.434 | 0.896 | 0.879 | 0.914 | 0.717 | 0.671 | 0.743 | 1.285 | 1.268 | 1.294 |
| ConvNeXt-Base | Max | Arm A | 0.769 | 0.753 | 0.784 | 0.901 | 0.895 | 0.908 | 1.063 | 1.011 | 1.175 | −0.260 | −0.277 | −0.233 |
| ConvNeXt-Base | Max | Arm B | 0.453 | 0.420 | 0.476 | 0.886 | 0.850 | 0.921 | 0.663 | 0.633 | 0.728 | 0.987 | 0.952 | 1.021 |
| ConvNeXt-Base | Max | Arm C | 0.437 | 0.398 | 0.465 | 0.895 | 0.857 | 0.929 | 1.423 | 1.150 | 1.513 | −0.673 | −0.804 | −0.302 |
| ConvNeXt-Base | Max | Arm A-restricted | 0.453 | 0.420 | 0.476 | 0.886 | 0.850 | 0.921 | 0.661 | 0.632 | 0.721 | 0.978 | 0.944 | 1.012 |
| ConvNeXt-Base | Mean | Arm A | 0.718 | 0.703 | 0.736 | 0.900 | 0.890 | 0.910 | 1.139 | 1.061 | 1.259 | 0.177 | 0.160 | 0.197 |
| ConvNeXt-Base | Mean | Arm B | 0.363 | 0.330 | 0.392 | 0.884 | 0.850 | 0.921 | 0.686 | 0.652 | 0.737 | 1.204 | 1.170 | 1.227 |
| ConvNeXt-Base | Mean | Arm C | 0.371 | 0.344 | 0.400 | 0.899 | 0.886 | 0.921 | 1.422 | 1.356 | 1.551 | −0.436 | −0.632 | −0.350 |
| ConvNeXt-Base | Mean | Arm A-restricted | 0.362 | 0.325 | 0.397 | 0.889 | 0.871 | 0.914 | 0.704 | 0.668 | 0.755 | 1.291 | 1.256 | 1.308 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm A | 0.679 | 0.659 | 0.697 | 0.905 | 0.892 | 0.911 | 1.148 | 1.114 | 1.179 | −0.253 | −0.275 | −0.207 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm B | 0.440 | 0.406 | 0.459 | 0.901 | 0.886 | 0.921 | 0.750 | 0.725 | 0.785 | 1.111 | 1.085 | 1.139 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm C | 0.472 | 0.432 | 0.499 | 0.899 | 0.879 | 0.929 | 1.060 | 0.928 | 1.246 | −0.177 | −0.421 | 0.003 |
| DINOv2-B/14 earlier pipeline (supplementary) | Max | Arm A-restricted | 0.425 | 0.392 | 0.454 | 0.902 | 0.886 | 0.921 | 0.726 | 0.704 | 0.762 | 1.091 | 1.066 | 1.118 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm A | 0.617 | 0.605 | 0.633 | 0.900 | 0.892 | 0.912 | 1.224 | 1.191 | 1.252 | 0.159 | 0.143 | 0.190 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm B | 0.375 | 0.344 | 0.401 | 0.902 | 0.871 | 0.921 | 0.786 | 0.752 | 0.824 | 1.310 | 1.291 | 1.330 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm C | 0.413 | 0.362 | 0.453 | 0.901 | 0.879 | 0.936 | 1.320 | 0.994 | 1.722 | −0.305 | −0.835 | 0.129 |
| DINOv2-B/14 earlier pipeline (supplementary) | Mean | Arm A-restricted | 0.380 | 0.362 | 0.409 | 0.896 | 0.879 | 0.914 | 0.807 | 0.774 | 0.843 | 1.380 | 1.366 | 1.395 |


### Table S7.3. Post-protocol analysis: operating point using a fixed threshold

Entries average the ten patient-level partitions. When Arm A's per-fold 90th-percentile thresholds are applied to Arm A-restricted patient scores, retained-negative specificity equals Arm A-restricted specificity at Arm A thresholds because patient scores are identical. Thresholds and rates use three decimal places.

| Feature set | Pooling | Mean threshold, Arm A | Mean threshold, Arm A-restricted | Sensitivity, Arm A at Arm A threshold | Specificity, Arm A at Arm A threshold | Sensitivity, Arm A-restricted at Arm A threshold | Specificity, Arm A-restricted at Arm A threshold | Sensitivity, Arm A-restricted at own threshold | Specificity, Arm A-restricted at own threshold | Specificity, retained negatives at Arm A threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | 0.668 | 0.847 | 0.732 | 0.901 | 0.732 | 0.699 | 0.503 | 0.909 | 0.699 |
| DINOv2-B/14 reference | Mean | 0.579 | 0.785 | 0.684 | 0.904 | 0.684 | 0.726 | 0.414 | 0.899 | 0.726 |
| CLIP ViT-B/16 | Max | 0.649 | 0.873 | 0.778 | 0.904 | 0.778 | 0.668 | 0.483 | 0.894 | 0.668 |
| CLIP ViT-B/16 | Mean | 0.565 | 0.821 | 0.737 | 0.906 | 0.737 | 0.720 | 0.410 | 0.896 | 0.720 |
| ConvNeXt-Base | Max | 0.674 | 0.890 | 0.769 | 0.901 | 0.769 | 0.694 | 0.453 | 0.886 | 0.694 |
| ConvNeXt-Base | Mean | 0.586 | 0.839 | 0.718 | 0.900 | 0.718 | 0.714 | 0.362 | 0.889 | 0.714 |


### Table S8.1. Pre-protocol observations: exploratory partition under the earlier DINOv2 pipeline

An exploratory single partition run with the earlier DINOv2 feature pipeline (squash resize to 224x224; patch-token mean). Bootstrap: 2,000 draws, seed 0. Seen before the protocol, these values never served as a primary estimate.

| Arm | Description | Patients | Images | AUROC | CI low | CI high |
|---|---|---|---|---|---|---|
| Arm A | Train and evaluate on all images | 1373 | 2298 | 0.889 | 0.872 | 0.905 |
| Arm A-restricted | Arm A's fits, all images of the biopsied patients | 783 | 1478 | 0.780 | 0.739 | 0.819 |
| Arm B | Arm A's fits, evaluated on biopsied images only | 783 | 1342 | 0.790 | 0.749 | 0.830 |
| Arm C | Train and evaluate on biopsied images only | 783 | 1342 | 0.783 | 0.742 | 0.824 |


### Table S8.2. Observations predating the protocol: paired differences on the 783-patient shared panel

Paired bootstrap differences clustered by patient (2,000 draws, seed 0), four decimal places.

| Paired difference | Point | CI low | CI high |
|---|---|---|---|
| B minus C | 0.0068 | −0.0267 | 0.0411 |
| A-restricted minus B | −0.0103 | −0.0247 | −0.0009 |
| A-restricted minus C | −0.0035 | −0.0403 | 0.0338 |


### Table S8.3. Inner-loop pooling comparison and earlier baseline (seen before the four-arm exploratory analysis)

Prior to the four-arm exploratory analysis, we had looked at an earlier baseline and at a comparison of inner-loop pooling rules on the same data. The baseline's internal timestamp read 18:10:00 UTC on 17 December 2026, after the data mirror start at 18:09:46 UTC. Its recorded file modification time was 18:00:40 UTC. Such records are local and lack an independent timestamp. The original file stayed untouched. Choosing maximum pooling for the primary analysis followed this pooling comparison. Both pooling rules chose the same lambda in all five folds and produced identical AUROC.

| Analysis | Patients | AUROC | CI low | CI high |
|---|---|---|---|---|
| First baseline, all patients | 1373 | 0.889 | 0.872 | 0.905 |
| First baseline, biopsied patients only (descriptive) | 783 | 0.792 | 0.752 | 0.832 |
| Pooling comparison, inner-max (outer max) | 1373 | 0.889 | 0.872 | 0.905 |
| Pooling comparison, inner-mean (outer max) | 1373 | 0.889 | 0.872 | 0.905 |


### Table S8.4. First-baseline timing record

Both the data mirror start and the recorded file modification time precede the internal timestamp field. As a local record, a modification time is weaker evidence than an external record; the original frozen file remained unmodified.

| Timing record | Value (UTC) |
|---|---|
| Internal timestamp field (frozen_utc) | 18:10:00Z |
| Data mirror start | 18:09:46Z |
| Recorded file modification time | 18:00:40Z |
| First scoring run | 19:49:07Z |


### Table S9.1. Post-protocol analysis: AUROC by anatomical-region subgroup, Arm A (max pooling)

Descriptive only; averages over the ten patient-level partitions, with a 95% percentile bootstrap CI (5,000 draws, seed 20261220). Only cells holding at least ten positive and ten negative patients appear; the 'other' row pools regions tabulated by count in Table S9.3.

| Region | Positives | Negatives | DINOv2-B/14 reference AUROC | DINOv2-B/14 reference 95% CI | CLIP ViT-B/16 AUROC | CLIP ViT-B/16 95% CI | ConvNeXt-Base AUROC | ConvNeXt-Base 95% CI |
|---|---|---|---|---|---|---|---|---|
| ARM | 27 | 56 | 0.944 | 0.892 to 0.984 | 0.873 | 0.771 to 0.956 | 0.924 | 0.858 to 0.978 |
| BACK | 43 | 63 | 0.942 | 0.901 to 0.976 | 0.928 | 0.872 to 0.973 | 0.924 | 0.867 to 0.970 |
| CHEST | 58 | 59 | 0.960 | 0.930 to 0.984 | 0.944 | 0.903 to 0.977 | 0.954 | 0.916 to 0.984 |
| EAR | 21 | 12 | 0.844 | 0.677 to 0.968 | 0.917 | 0.803 to 0.992 | 0.887 | 0.751 to 0.982 |
| FACE | 141 | 158 | 0.893 | 0.857 to 0.925 | 0.901 | 0.865 to 0.934 | 0.895 | 0.856 to 0.929 |
| FOREARM | 36 | 153 | 0.876 | 0.814 to 0.930 | 0.926 | 0.883 to 0.961 | 0.892 | 0.827 to 0.945 |
| HAND | 11 | 37 | 0.922 | 0.837 to 0.981 | 0.903 | 0.787 to 0.989 | 0.911 | 0.788 to 0.990 |
| NECK | 25 | 17 | 0.886 | 0.768 to 0.969 | 0.849 | 0.702 to 0.961 | 0.871 | 0.733 to 0.973 |
| NOSE | 65 | 19 | 0.739 | 0.621 to 0.844 | 0.858 | 0.756 to 0.940 | 0.718 | 0.581 to 0.842 |
| THIGH | 15 | 25 | 0.815 | 0.680 to 0.927 | 0.793 | 0.647 to 0.921 | 0.874 | 0.760 to 0.960 |
| mixed | 189 | 95 | 0.919 | 0.882 to 0.950 | 0.928 | 0.895 to 0.957 | 0.929 | 0.899 to 0.957 |
| other | 12 | 36 | 0.807 | 0.657 to 0.936 | 0.799 | 0.629 to 0.936 | 0.857 | 0.744 to 0.945 |


### Table S9.2. Post-protocol analysis: AUROC by anatomical-region subgroup, Arm A-restricted (max pooling)

Descriptive only; averages over the ten patient-level partitions, with a 95% percentile bootstrap CI (5,000 draws, seed 20261220). Only cells with at least ten positives and ten negatives appear; the 'other' row pools regions tabulated by count in Table S9.3.

| Region | Positives | Negatives | DINOv2-B/14 reference AUROC | DINOv2-B/14 reference 95% CI | CLIP ViT-B/16 AUROC | CLIP ViT-B/16 95% CI | ConvNeXt-Base AUROC | ConvNeXt-Base 95% CI |
|---|---|---|---|---|---|---|---|---|
| ARM | 27 | 13 | 0.819 | 0.632 to 0.963 | 0.776 | 0.616 to 0.911 | 0.827 | 0.680 to 0.949 |
| BACK | 43 | 14 | 0.915 | 0.835 to 0.974 | 0.845 | 0.703 to 0.952 | 0.863 | 0.758 to 0.949 |
| CHEST | 58 | 11 | 0.958 | 0.893 to 0.998 | 0.925 | 0.832 to 0.985 | 0.952 | 0.895 to 0.989 |
| FACE | 141 | 26 | 0.748 | 0.648 to 0.839 | 0.732 | 0.621 to 0.833 | 0.740 | 0.637 to 0.835 |
| FOREARM | 36 | 15 | 0.545 | 0.368 to 0.722 | 0.637 | 0.466 to 0.804 | 0.624 | 0.443 to 0.795 |
| THIGH | 15 | 10 | 0.677 | 0.433 to 0.888 | 0.687 | 0.453 to 0.892 | 0.792 | 0.607 to 0.937 |
| mixed | 189 | 20 | 0.805 | 0.680 to 0.907 | 0.821 | 0.708 to 0.909 | 0.820 | 0.726 to 0.904 |
| other | 134 | 31 | 0.799 | 0.719 to 0.871 | 0.785 | 0.694 to 0.866 | 0.742 | 0.642 to 0.832 |


### Table S9.3. Post-protocol analysis: region cells with counts only (fewer than ten positives or negatives)

Cells below ten positives and ten negatives are given as counts alone, with no AUROC, and are pooled into the 'other' row of Tables S9.1 and S9.2.

| Arm | Region | Positives | Negatives |
|---|---|---|---|
| Arm A | ABDOMEN | 2 | 16 |
| Arm A | FOOT | 3 | 7 |
| Arm A | LIP | 7 | 3 |
| Arm A | SCALP | 0 | 10 |
| Arm A-restricted | ABDOMEN | 2 | 3 |
| Arm A-restricted | EAR | 21 | 3 |
| Arm A-restricted | FOOT | 3 | 5 |
| Arm A-restricted | HAND | 11 | 8 |
| Arm A-restricted | LIP | 7 | 2 |
| Arm A-restricted | NECK | 25 | 4 |
| Arm A-restricted | NOSE | 65 | 5 |
| Arm A-restricted | SCALP | 0 | 1 |


### Table S9.4. Post-protocol analysis: AUROC by skin-type subgroup in the biopsied cohort, Arm A-restricted (max pooling)

Descriptive only; averages over the ten patient-level partitions, with a 95% percentile bootstrap CI. Cells appear only where at least ten positive and ten negative patients exist. Arm A biopsied-cohort cells equal Arm A-restricted values.

| Skin type (Fitzpatrick) | Positives | Negatives | DINOv2-B/14 reference AUROC | DINOv2-B/14 reference 95% CI | CLIP ViT-B/16 AUROC | CLIP ViT-B/16 95% CI | ConvNeXt-Base AUROC | ConvNeXt-Base 95% CI |
|---|---|---|---|---|---|---|---|---|
| II | 390 | 70 | 0.794 | 0.742 to 0.844 | 0.772 | 0.712 to 0.827 | 0.782 | 0.725 to 0.835 |
| III | 163 | 44 | 0.784 | 0.705 to 0.856 | 0.805 | 0.735 to 0.869 | 0.782 | 0.708 to 0.850 |
| IV | 19 | 15 | 0.905 | 0.775 to 0.989 | 0.828 | 0.648 to 0.964 | 0.828 | 0.650 to 0.967 |


### Table S9.5. Post-protocol analysis: skin-type cells with counts only (fewer than ten positives or negatives)

Cells below ten positives and ten negatives are given as counts alone, with AUROC omitted.

| Skin type (Fitzpatrick) | Positives | Negatives |
|---|---|---|
| I | 67 | 6 |
| V | 4 | 4 |
| VI | 0 | 1 |
| missing | 0 | 0 |
| inconsistent | 0 | 0 |

Below, three source reports are transcribed as the search logs. All dates are UTC: the searches carry 2026-12-20 and the novelty framing check 2026-12-21. Recorded query strings appear unaltered.

On 20 December 2026 we searched Europe PMC, PubMed, OpenAlex, arXiv, Semantic Scholar and general web search. Google Scholar blocked our queries. Semantic Scholar's relevance endpoint was unavailable, but its bulk endpoint yielded 119 records across 51 successful queries, representing 90 unique records. Another reference check happened on 21 December 2026. No report of the same full-cohort versus biopsy-restricted comparison on PAD-UFES-20 emerged in this search. Retrieval limits and incomplete full-text screening could have missed relevant work.


### Table S10.1. Literature search: scope and dates

All dates are UTC.

| Source report | Search date (UTC) | Databases / APIs and scope |
|---|---|---|
| Literature search report | 2026-12-20 (UTC) | Databases/APIs: Europe PMC REST, PubMed E-utilities, OpenAlex API, arXiv API, general web search (web_search tool), Zenodo/Research Square/publisher pages. Semantic Scholar was attempted once and returned HTTP 429. Google Scholar was not queried in this search (no access). |
| Search gap report | 2026-12-20 (UTC) | Google Scholar blocked our queries; Semantic Scholar Graph API bulk search; general web search fallback; API verification checks (Crossref, Europe PMC REST, arXiv API, Zenodo API, Unpaywall). |
| Verified references, novelty framing check | 2026-12-21 (UTC) | Europe PMC full-text queries combining PAD-UFES-20 with biopsy / histopath* / verification / spectrum bias / selection bias / partial verification / case mix; Google Scholar was not queried in this check, because earlier queries had been blocked. |


### Table S10.2. Europe PMC queries (searched 2026-12-20 UTC; relevance order; resultType=lite)

Query strings as run (condensed in the source report); recorded hit counts and records screened.

| Tag | Query string | Hits | Screening depth |
|---|---|---|---|
| E1 | "PAD-UFES-20" | 147 | top 100 titles |
| E2 | "PAD-UFES-20" AND (biopsy-confirmed OR "biopsy confirmed" OR "biopsy-proven" OR "biopsy proven") | 36 | 36 |
| E3 | "PAD-UFES-20" AND ("verification bias" OR "partial verification" OR "spectrum bias") | 3 | 3 |
| E4 | "PAD-UFES-20" AND ("patient-level" OR "patient level" OR "patient-level split") | 16 | 16 |
| E5 | "PAD-UFES-20" AND (leakage OR "data leakage") | 36 | 36 |
| E6 | "PAD-UFES-20" AND ("full dataset" OR "complete dataset" OR "entire dataset") AND (biopsy OR "biopsy-confirmed") | 7 | 7 |
| E7 | "PAD-UFES-20" AND (subset OR "restricted to" OR "restricting") AND biopsy | 29 | 29 |
| E8 | "PAD-UFES-20" AND ("58.4" OR "58.4%" OR "biopsy-confirmed lesions") | 12 | 12 |
| E9 | "PAD-UFES-20" AND (biopsed OR "biopsy-proven subset" OR "biopsy-confirmed subset" OR "histopathologically confirmed" OR "only biopsy" OR "only lesions that underwent biopsy" OR "biopsied samples") | 5 | 5 |
| E10 | "PAD-UFES" AND ("biopsy" AND ("subgroup" OR "sub-analysis" OR "sensitivity analysis")) | 15 | 15 |
| E11 | ("biopsy-confirmed" OR "biopsy-proven") AND ("skin lesion" OR dermatolog*) AND ("verification bias" OR "partial verification" OR "spectrum effect") | 16 | 16 |
| E12 | "PAD-UFES-20" AND ("biopsy status" OR "biopsy-confirmed cases" OR "biopsy-proven cases" OR "biopsied lesions" OR "biopsy-confirmed lesions") | 4 | 4 |
| E13 | "PAD-UFES-20" AND ("we filtered" OR "filtered the dataset" OR "selected only" OR "only the biopsy" OR "subgroup analysis by biopsy") | 4 | 4 |
| E14 | "PAD-UFES-20" AND ("clinical consensus" OR "expert consensus") AND (biopsy OR biopsied) AND (performance OR accuracy OR AUC OR AUROC) | API error response (no hitCount) | 0 |
| E15 | "PAD-UFES-20" AND (biopsy OR biopsed) AND ("our results" OR "we found" OR "performance") | 48 | top 25 titles |
| E16 | (SRC:PPR) AND "PAD-UFES-20" AND (biopsy OR biopsed) | 2 | 2 |
| E17 | SRC:PPR AND "PAD-UFES-20" AND ("verification" OR "biopsy-confirmed" OR "biopsy-proven") | 1 | 1 |
| E18 | "PAD-UFES-20" AND ("biopsy" AND ("compared" OR "difference" OR "gap") AND ("full" OR "all")) | 49 | top 25 titles |
| E19 | HAM10000 AND ("histo" OR "histopathology" OR "confocal" OR "follow-up") AND ("subset" OR "ground truth" OR "comparison") | 260 | top 100 titles |
| E20 | HAM10000 AND ("verification" OR "confirmed by") | 295 | top 100 titles |
| E21 | ISIC AND ("histopathology-confirmed" OR "histologically confirmed" OR "biopsy-confirmed") AND ("subset" OR "compare" OR "comparison") | 40 | 40 titles |
| E22 | (Derm7pt OR Fitzpatrick17k OR "SD-198" OR DDI) AND (verification OR "ground truth" OR "biopsy" OR confirmed) AND (performance OR comparison OR subset) | API error response (no hitCount) | 0 |
| E23 | HAM10000 AND ("dx_type" OR "dx type") | 7 | 7 |
| E24 | HAM10000 AND ("histo" AND "follow_up" AND "confocal" AND "consensus") | 2 | 2 |
| E25 | "ISIC 2020" AND ("verification" OR "biopsy" OR "ground truth") AND ("performance" OR "comparison") | 121 | top 25 titles |
| E26 | MILK10k AND ("ground truth" OR "confirmation method" OR "biopsy" OR "verification") | 11 | 11 |
| E27 | "patient-centric dataset" AND melanoma AND ("verification" OR "biopsy") | 3 | 3 |
| E28 | HAM10000 AND ("only histopathology" OR "histopathology-confirmed subset" OR "histologically confirmed subset" OR "restricted to histopathology" OR "biopsy-confirmed subset") | 1 | 1 |
| E29 | "ISIC 2019" AND ("histopathology-confirmed" OR "confirmed by histopathology" OR "histologically confirmed") AND (subset OR restricted OR restriction) | 6 | 6 |
| E30 | ("HAM10000" OR "ISIC") AND ("verification type" OR "ground truth provenance" OR "diagnostic confirmation method") AND (performance OR accuracy OR AUROC) | 0 | 0 |
| E31 | "diagnosis_confirm_type" OR "diagnosis confirm type" | 1 | 1 |
| E32 | BCN20000 AND (verification OR "follow-up" OR "histopathology" OR "confirm") AND (subset OR performance OR comparison) | 47 | top 20 titles |
| E33 | "ISIC 2020" AND ("follow-up" OR "follow_up") AND ("histopatholog") AND (performance OR subset) | 0 | 0 |
| E34 | TITLE:("verification bias" OR "partial verification bias") AND (TITLE:"artificial intelligence" OR TITLE:"machine learning" OR TITLE:"deep learning" OR TITLE:AI) | 0 | 0 |
| E35 | TITLE:("verification bias") AND (TITLE:"diagnostic accuracy" OR TITLE:"diagnostic test") | 20 | 20 |
| E36 | TITLE:("spectrum bias" OR "spectrum effect") AND (TITLE:"diagnostic" OR TITLE:"evaluation" OR TITLE:"accuracy") | 25 | 25 |
| E37 | TITLE:("case-mix" OR "case mix") AND TITLE:("diagnostic accuracy" OR "AUROC" OR "AUC" OR "clinical prediction") | 2 | 2 |
| E38 | TITLE:("QUADAS-2" OR "QUADAS-AI" OR "QUADAS-3") | 22 | 22 |


### Table S10.3. PubMed E-utilities queries on title/abstract (searched 2026-12-20 UTC)

| Tag | Query string | Hits | Screening depth |
|---|---|---|---|
| P1 | ("verification bias"[tiab] OR "partial verification bias"[tiab]) AND ("artificial intelligence"[tiab] OR "machine learning"[tiab] OR "deep learning"[tiab] OR "neural network"[tiab]) | 10 | 10 |
| P2 | ("verification bias"[tiab] OR "partial verification bias"[tiab]) AND (dermatolog*[tiab] OR skin[tiab]) | 4 | 4 |
| P3 | ("spectrum bias"[tiab] OR "case-mix"[tiab] OR "case mix"[tiab]) AND ("artificial intelligence"[tiab] OR "machine learning"[tiab] OR "deep learning"[tiab]) | 117 | top 30 by relevance (surfaced PMID 36713099, 40359732, 41095870 etc.) |
| P4 | ("verification bias"[tiab]) AND (radiology[tiab] OR imaging[tiab] OR AUROC[tiab] OR AUC[tiab]) | 95 | top 30 by relevance (surfaced PMID 29595130, 31302605, 11902502, 21440329 etc.) |
| P5 | HAM10000[tiab] AND (histopathology[tiab] OR consensus[tiab] OR follow-up[tiab] OR confocal[tiab]) AND (subset[tiab] OR "ground truth"[tiab] OR verification[tiab] OR performance[tiab]) | 3 | 3 |
| P6 | ISIC[tiab] AND (verification[tiab] OR "biopsy-confirmed"[tiab] OR "histopathology-confirmed"[tiab] OR "ground truth"[tiab]) AND (subset[tiab] OR performance[tiab] OR comparison[tiab]) | 14 | 14 |
| P7 | dermatolog*[tiab] AND (verification[tiab] OR "biopsy-confirmed"[tiab] OR "biopsy-proven"[tiab] OR "histopathologically confirmed"[tiab]) AND (performance[tiab] OR accuracy[tiab]) AND ("deep learning"[tiab] OR "artificial intelligence"[tiab] OR "neural network"[tiab] OR classifier[tiab]) | 29 | 29 |


### Table S10.4. Queries to the OpenAlex API (2026-12-20 UTC search)

Table S10.10 records the boolean syntax test and its totals.

| Tag | Query or lookup | Hits | Screening depth |
|---|---|---|---|
| O1 | works?search=PAD-UFES-20 (full-text search) | 1,982 | top 5 titles viewed (not exhaustive) |
| O2 | Data-paper lookup filter=doi:10.1016/j.dib.2020.106221; OpenAlex ID W3038745921 | cited_by_count 607 | record lookup |
| O3 | filter=cites:W3038745921 | 589 | fetched in 3 pages of 200; all 589 titles/years/DOIs saved locally; keyword title screen: 8 title hits |
| O4.1 | fulltext.search: biopsy-confirmed | 69 | full-text search count within the citing works |
| O4.2 | fulltext.search: "biopsy confirmed" | 17 | full-text search count within the citing works |
| O4.3 | fulltext.search: biopsy-proven | 41 | full-text search count within the citing works |
| O4.4 | fulltext.search: "patient-level" | 73 | full-text search count within the citing works |
| O4.5 | fulltext.search: "data leakage" | 55 | full-text search count within the citing works |
| O4.6 | fulltext.search: "verification bias" | 3 | full-text search count within the citing works |
| O4.7 | fulltext.search: "partial verification" | 0 | full-text search count within the citing works |
| O4.8 | fulltext.search: subset | 218 | full-text search count within the citing works |
| O4.9 | fulltext.search: biopsied | 130 | full-text search count within the citing works |
| O4.10 | fulltext.search: "biopsy-confirmed subset" | 0 | full-text search count within the citing works |
| O4.11 | fulltext.search: "biopsy-proven subset" | 0 | full-text search count within the citing works |
| O4.12 | fulltext.search: "only biopsy-confirmed" | 0 | full-text search count within the citing works |
| O4.13 | fulltext.search: "restricted to biopsy-confirmed" | 0 | full-text search count within the citing works |
| O4.14 | fulltext.search: "biopsy-confirmed cohort" | 1 | full-text search count within the citing works |
| O4.15 | fulltext.search: "biopsy-proven lesions" | 0 | full-text search count within the citing works |
| O4.16 | fulltext.search: "biopsy-confirmed lesions" | 2 | full-text search count within the citing works |
| O4.17 | fulltext.search: "all lesions were biopsy" | 0 | full-text search count within the citing works |
| O4.18 | fulltext.search: "verification bias" | 3 | full-text search count within the citing works |
| O5 | work lookup: DOI 10.21203/rs.3.rs-10718552/v1 (case-mix AUROC-gap preprint abstract) | — | abstract lookup |


### Table S10.5. arXiv API queries (2026-12-20 UTC search)

| Tag | Query string | Hits | Screening depth |
|---|---|---|---|
| A1 | all:"PAD-UFES-20" (2007.00478 etc.) | 17 | 17 entries, abstracts keyword-screened |
| A2 | all:"verification bias" | 8 | 8 titles |
| A3 | all:"spectrum bias" AND (machine OR deep OR artificial) | 6 | 6 titles |
| A4 | all:"partial verification bias" | 3 | 3 titles |
| A5 | id_list fetches: 2610.12059, 2509.12217, 2608.16198, 2501.08962, 2309.06961 (plus web pages for 2501.08962 / 2309.06961) | 5 | 5 abstracts |


### Table S10.6. Semantic Scholar Graph API bulk queries (2026-12-20 UTC search)

Boolean syntax: + denotes AND, | denotes OR, spaces or terms denote OR, quotation marks denote a phrase; year=1970-2027; every returned title and abstract snippet underwent screening. Query strings show the separator restored.

| Block | Tag | Query string | Hits total | Screened |
|---|---|---|---|---|
| Required topics | Q1 | PAD-UFES-20 biopsy | 6 | 6 |
| Required topics | R1 | "PAD-UFES-20" + biopsy | 6 | 6 |
| Required topics | Q2 | PAD-UFES-20 "biopsy-proven" evaluation | failed (429 ×3) | 0 |
| Required topics | R2 | "PAD-UFES-20" + "biopsy-proven" + evaluation | 1 | 1 |
| Required topics | R2b | "PAD-UFES-20" + "biopsy-proven" | 1 | 1 |
| Required topics | R2c | "PAD-UFES-20" + "biopsy-confirmed" | 1 | 1 |
| Required topics | V1 | "PAD-UFES-20" "biopsy-confirmed" | 1 | 1 |
| Required topics | Q3 | dermatology AI verification bias | 7 | 7 |
| Required topics | R3 | dermatology + "verification bias" | 0 | 0 |
| Required topics | R3b | "verification bias" + skin + lesion | 4 | 4 |
| Required topics | R3c | "verification bias" + dermatology + AI | 0 | 0 |
| Required topics | R3d | "verification bias" + skin + classifier | 0 | 0 |
| Required topics | R3e | "verification bias" + skin + cancer | 3 | 3 |
| Required topics | R14 | dermatology + "verification bias" + deep learning | 0 | 0 |
| Required topics | V4 | "verification bias" dermatology classifier | 0 | 0 |
| Required topics | S8 | skin + "verification bias" + performance | 2 | 2 |
| Required topics | Q4 | histopathology-confirmed subset AUROC | 3 | 3 |
| Required topics | R4 | "histopathology-confirmed" + subset + AUROC | 0 | 0 |
| Required topics | R4b | "histologically confirmed" + subset + AUROC | 4 | 4 |
| Required topics | R4c | "biopsy-confirmed" + subset + AUROC | 5 | 5 |
| Required topics | R4d | "biopsy-proven" + subset + AUROC | 2 | 2 |
| Required topics | R4e | "biopsy-confirmed" + subset + performance + skin | 2 | 2 |
| Required topics | R4f | "histologically confirmed" + subset + performance + skin | 5 | 5 |
| Required topics | R4g | "histopathology-confirmed" + subset + performance | 5 | 5 |
| Required topics | Q5 | partial verification bias machine learning | 20 | 20 |
| Required topics | R5 | "partial verification bias" + "machine learning" | 0 | 0 |
| Required topics | R5b | "partial verification bias" + "artificial intelligence" | 0 | 0 |
| Required topics | R5c | "partial verification bias" + "deep learning" | 0 | 0 |
| Required topics | V2 | PAD-UFES-20 biopsied | failed (429 ×3) | 0 |
| Required topics | V3 | "verification bias" skin lesion artificial intelligence | failed (429 ×3) | 0 |
| Required topics | V5 | "histopathology-confirmed" skin lesion subset | failed (429 ×3) | 0 |
| Required topics | V6 | PAD-UFES-20 "clinical consensus" biopsy | 0 | 0 |
| Required topics | V7 | "biopsy-confirmed subset" skin | 0 | 0 |
| Required topics | V8 | "histologically confirmed" subset performance skin lesion | 1 | 1 |
| PAD-UFES-20-specific variants | R6 | "PAD-UFES-20" + biopsied | 6 | 6 |
| PAD-UFES-20-specific variants | R7 | "PAD-UFES-20" + "clinical consensus" | 0 | 0 |
| PAD-UFES-20-specific variants | R8 | "PAD-UFES-20" + verification | 5 | 5 |
| PAD-UFES-20-specific variants | R9 | "PAD-UFES-20" + "biopsy" + subset | 1 | 1 |
| PAD-UFES-20-specific variants | R10 | "biopsy status" + skin + classifier | 0 | 0 |
| PAD-UFES-20-specific variants | R11 | "biopsy-proven" + "clinical consensus" + skin | 0 | 0 |
| PAD-UFES-20-specific variants | R12 | "PAD-UFES-20" + "full dataset" + biopsy | 0 | 0 |
| PAD-UFES-20-specific variants | R13 | "PAD-UFES-20" + "histopathology" + subset | 0 | 0 |
| Other-dataset variants | S1 | "HAM10000" + "ground truth" + performance | 7 | 7 |
| Other-dataset variants | S2 | "HAM10000" + histopathology + subset | 0 | 0 |
| Other-dataset variants | S3 | "HAM10000" + "dx_type" + performance | 0 | 0 |
| Other-dataset variants | S4 | "HAM10000" + confirmation + performance | 3 | 3 |
| Other-dataset variants | S5 | dermatology + "biopsy-proven" + "biopsy-confirmed" | 10 | 10 |
| Other-dataset variants | S6 | "skin lesion" + "histopathology-confirmed" + performance | 3 | 3 |
| Other-dataset variants | S7 | dermoscopy + "histologically verified" + performance | 1 | 1 |
| Other-dataset variants | S9 | ISIC + histology + performance + subset | 0 | 0 |
| Other-dataset variants | S10 | "Fitzpatrick17k" + verified + performance | 1 | 1 |
| Other-dataset variants | S11 | "MILK10k" + verification | 3 | 3 |
| Other-dataset variants | S12 | "MILK10k" + biopsy + performance | 0 | 0 |
| Other-dataset variants | S13 | "PAD-UFES-20" + "all lesions" + biopsy | 0 | 0 |
| Other-dataset variants | S14 | "biopsy" + "confirmation" + "ground truth" + skin + classifier | 0 | 0 |


### Table S10.7. General web searches from the literature search report (2026-12-20 UTC; up to ten results per query screened)

These searches returned snippets only; no full-text hits were claimed.

| Tag | Query string | Hits | Details |
|---|---|---|---|
| W1 | verification bias artificial intelligence diagnostic accuracy evaluation partial verification biased labels | 10 | — |
| W2 | PAD-UFES-20 biopsy-confirmed subset performance comparison full dataset | 10 | — |
| W3 | skin lesion AI verification bias "biopsy-confirmed" versus clinically diagnosed performance | 10 | — |
| W4 | arXiv 2026 verification bias machine learning medical imaging evaluation labels selection bias | failed (502 upstream) | — |
| W5 | MILK10k dataset ground truth biopsy histopathology clinical diagnosis label source dermatology challenge | 10 | — |
| W6 | HAM10000 ground truth verification histopathology confocal follow-up expert consensus performance comparison subset | 10 | — |
| W7 | verification bias deep learning radiologist diagnostic accuracy AI evaluation paper 2024 2025 | 10 | — |
| W8 | MILK10k ground truth confirmation method clinical diagnosis histopathology subgroup analysis | 10 | — |
| W9 | PAD-UFES-20 patient-level split leakage multiple lesions per patient evaluation critique | 10 | — |
| W10 | "PAD-UFES-20" non-biopsied biopsied comparison AUC performance subgroup | 10 | — |
| W11 | skin lesion classifier "partial verification bias" biopsy subset AUROC overestimation dermatology AI | 10 | — |
| W12 | "verification bias" dermatology "artificial intelligence" evaluation biopsy-confirmed subset performance study | 10 | mostly dictionary results; no relevant hit |
| W13 | HAM10000 dx_type histo follow_up consensus confocal performance comparison model accuracy by ground truth type | 10 | surfaced Zenodo/JUCS confirmation-type classification; HAM10000 paper |
| W14 | HAM10000 "histopathologically confirmed" subset versus "clinical diagnosis" classifier performance skin lesion | 10 | — |
| W15 | SD-198 Derm7pt DDI dataset ground truth diagnosis verified biopsy clinical diagnosis limitations | 10 | — |
| W16 | Derm7pt dataset Kawahara ground truth diagnosis clinical excision biopsy provenance | 8 | — |
| W17 | SD-198 skin disease dataset Sun 2017 ground truth diagnosis clinical dataset 198 categories | 8 | — |
| W18 | ISIC 2019 training set ground truth histopathology confirmed percentage diagnosis confirm type BCN20000 | 8 | — |
| W19 | "verification bias" dermatology AI skin cancer diagnostic accuracy study partial verification biopsy-confirmed underestimate sensitivity | 10 | — |
| W20 | dermatology image classifier evaluated on biopsy-confirmed versus clinically diagnosed lesions performance difference study | 10 | — |
| W21 | "spectrum bias" deep learning dermatology skin cancer classifier AUROC case mix prevalence | 10 | — |
| W22 | Pacheco Krohling "impact of patient clinical information" PAD-UFES-20 biopsy-proven subset samples experimental setup | 8 | — |
| W23 | PAD-UFES-20 patient-level split leakage multiple lesions per patient evaluation critique (duplicate wording variant) | same results as 9 | — |


### Table S10.8. General web search fallback from the search gap report (2026-12-20 UTC search)

These searches returned snippets only; no full-text hits were claimed.

| Tag | Query string | Results | Screening outcome |
|---|---|---|---|
| G1 | "PAD-UFES-20" biopsy-confirmed subset performance comparison full dataset 2026 | 10 | PAD-UFES-20 data paper/arXiv/Mendeley/GitHub/catalog, a review hit, "When Jack of All Trades…" (PMC12875639); no full-vs-biopsy comparison |
| G2 | dermatology AI "verification bias" biopsy-confirmed vs clinically diagnosed classifier performance 2026 | failed (502 upstream error) | — |
| G3 | dermatology AI verification bias biopsy-confirmed versus clinically diagnosed classifier performance skin lesion (retry of above) | 10 | systematic reviews/meta-analyses and DDI paper; no comparison |
| G4 | skin lesion classifier "histopathology-confirmed subset" AUROC performance comparison 2026 | failed (502 upstream error) | — |
| G5 | skin lesion classifier histopathology-confirmed subset AUROC comparison full cohort (retry) | 2 | NEJM AI MIDAS benchmark page, Stanford profile page; no comparison |
| G6 | "partial verification bias" machine learning diagnostic accuracy 2026 | 2 | workshop page, Aetna policy page (validation-bias mention); unrelated |


### Table S10.9. Verification checks for the search APIs (search gap report)

| Check and result |
|---|
| Crossref API: 34/34 candidate DOIs returned HTTP 200 with matching titles and authors. |
| Europe PMC REST (DOI search): 33/34 DOIs returned a record with an abstract; `10.3390/math14224264` is not indexed there (verified via Crossref/publisher). |
| arXiv API (`id_list`): all 8 IDs requested returned entries: 2610.12059v1, 2608.16198v1, 2501.08962v2, 2309.06961v2, 2509.12217v1, 1909.12912v1, 2007.00478v2, 2602.14356v1. |
| Europe PMC preprints: PPR1088886 (DOI 10.20944/preprints202509.1692.v1), PPR1156328 (DOI 10.21203/rs.3.rs-8847635.v1), PPR1345750 (DOI 10.21203/rs.3.rs-11239538/v1), PPR1334855 (DOI 10.21203/rs.3.rs-10718552/v1) — all found. |
| Zenodo API: record 14955340 → DOI 10.3897/jucs.118220 (JUCS 31(2):113–135, published 2025-02-28). |
| Unpaywall: OA locations found only for Whiting 2004 (hdl.handle.net/11380/1286647 → Cloudflare-blocked), O'Sullivan 2018 (ORA Oxford PDF; fetched), Krag 2025 (Elsevier redirect; paywalled), Arifin 2022 (arXiv PDF), QUADAS-AI (Birmingham repository; Cloudflare-blocked). |
| Publisher pages probed: NEJM, Annals (ACP), Wiley, BMJ EBM, ScienceDirect — HTTP 403 Cloudflare ("Just a moment…"); JSTOR — JS "Client Challenge". No full text obtained from these. |


### Table S10.10. Search totals, screening notes and the novelty framing check

| # | Source report | Note |
|---|---|---|
| 1 | Literature search report (2026-12-20) | All searches run 2026-12-20 (UTC). Databases/APIs: Europe PMC REST, PubMed E-utilities, OpenAlex API, arXiv API, general web search (`web_search` tool), Zenodo/Research Square/publisher pages (via `web_fetch`). Semantic Scholar was attempted once and returned HTTP 429. Google Scholar was not queried in this search (no access). |
| 2 | Literature search report (2026-12-20) | Also: 50+ targeted record lookups by DOI/title/EXT_ID (e.g., 10.2307/2530820; 10.1056/nejm197810262991705; 10.7326/0003-4819-140-3-200402030-00010; 10.1111/1541-0420.00019; 10.1186/1471-2288-8-75; 10.1136/bmjebm-2018-110919; 10.7326/0003-4819-137-7-200210010-00011; 10.2307/2531595; 10.1002/sim.9311; 10.1016/j.jclinepi.2022.01.022; 10.1186/s12874-025-02621-2; 10.1016/j.jid.2025.06.1594; 10.1016/j.jaad.2026.03.069; 10.3390/diagnostics15233052; 10.3390/cancers17213447; 10.1093/ehjdh/ztab061; 10.1016/j.ejrad.2025.112161; 10.2196/59452 etc.) and full-text XML fetches via NCBI E-utilities for ~60 PMCIDs (e.g., PMC7479321, PMC13719965, PMC12188081, PMC12938916, PMC12303293, PMC13702939, PMC13550551, PMC13402622, PMC11815297, PMC11787307, PMC13858718, PMC11604664, PMC7843971, PMC9374341, PMC6091241, PMC10584927, PMC11183228, PMC10349833, PMC9616944, PMC12424468, PMC13168290, PMC13503801, etc.). |
| 3 | Literature search report (2026-12-20) | Also fetched directly by URL: `pmc.ncbi.nlm.nih.gov`/Europe PMC/NCBI efetch full texts; `nature.com` (HAM10000, QUADAS-AI), `mdpi.com` (Mathematics 14224264), `researchsquare.com` (rs-11239538), `arxiv.org` (2501.08962, 2309.06961), `github.com/jeremykawahara/derm7pt`, `zenodo.org/records/14955340`, `ar5iv.labs.arxiv.org/html/1909.12912`, `doi.org` redirects (MILK10k/BCC papers — MILK10k JID timed out). |
| 4 | Literature search report (2026-12-20) | Search summary counts for the novelty statement: 147 Europe PMC records mention PAD-UFES-20 (top 100 titles viewed; targeted full-text queries cover all biopsy-related terms); 589 citing works of the PAD-UFES-20 paper screened at title level; 17 arXiv entries; approximately 1,980 OpenAlex full-text matches (head only); no record or snippet matched the four-arm comparison or a full-vs-biopsy-confirmed performance report on PAD-UFES-20. |
| 5 | Search gap report (2026-12-20) | Google Scholar blocked our queries: three query attempts were blocked by a JavaScript bot challenge; 0 hits screened. Mitigated with Semantic Scholar bulk search (Table S10.6) and general web search (Table S10.8). |
| 6 | Search gap report (2026-12-20) | The relevance endpoint `GET /graph/v1/paper/search` returned HTTP 429 ("Too Many Requests") on every attempt, before and after cooldowns; it was not usable. |
| 7 | Search gap report (2026-12-20) | The bulk endpoint `GET /graph/v1/paper/search/bulk` worked when requests were spaced (retried with backoff; rate-limited requests were retried up to 6 times). All queries used `year=1970-2027` and fields `title,year,externalIds,venue,abstract`. |
| 8 | Search gap report (2026-12-20) | Boolean syntax verified empirically: `+` = AND, `\|` = OR, spaces/terms = OR, `"..."` = phrase. Test: `dermatology +"verification bias"` → total 0; `dermatology \|"verification bias"` → total 176,931 (only the top 8 of that OR result were viewed; not counted in the screened totals below). |
| 9 | Search gap report (2026-12-20) | Totals: 51 successful query requests (9 plain-semantics + 28 AND batch 1 + 14 AND batch 2) → 119 returned records, 90 unique records (DOI/arXiv/title). Screening: every returned title and abstract snippet was screened; full abstracts were read for candidate records (skin/dermatology/verification-bias hits). None reported a full-vs-biopsy/histology-confirmed performance comparison on a skin dataset. |
| 10 | Search gap report (2026-12-20) | Failed after retries (HTTP 429, no result): plain `Q2`, `V2`, `V3`, `V5`, and test `"verification bias" +classifier +skin`. |
| 11 | Novelty framing check (2026-12-21) | Europe PMC full-text queries combining "PAD-UFES-20" with biopsy / histopath* / verification / spectrum bias / selection bias / partial verification / case mix returned 77, 15 and 1 hits; screened titles and abstracts did not report a full-cohort vs biopsy-confirmed performance comparison. Limits: titles were scanned rather than all full texts, and Google Scholar was not queried in this check, because earlier queries had been blocked; absence of hits is not proof. |


### Table S10.11. Literature search update and metadata-field note (2026-12-30 UTC)

Note on query spelling: in Tables S10.2 and S10.6, `biopsed` is the literal column name used in PAD-UFES-20's published `metadata.csv` (Pacheco et al. 2020) and was intentionally included as a search variant alongside `biopsied`.

| Database / API | Date (UTC) | Query / scope | Hits | Screening outcome |
|---|---|---|---|---|
| arXiv API | 2026-12-30 | `all:"PAD-UFES-20" AND (biopsy OR biopsied OR verification OR spectrum OR histopath)`; `all:"ISIC 2020" AND (biopsy OR histopath OR verification OR spectrum OR shortcut OR confounding)`; `(verification bias OR spectrum effect OR spectrum bias) AND (skin OR dermatology OR melanoma OR lesion)` | 1, 1, 0 | `2007.00478v2` (PAD-UFES-20 dataset paper); `2611.02119v2` (concept-level melanoma diffusion counterfactuals, not a biopsy-subset comparison); 0 hits on the third query. |
| OpenAlex API | 2026-12-30 | Works citing PAD-UFES-20 (`W3038745921`, 2025–2026) and ISIC 2020 (`W3049146198`, 2024–2026) filtered on biopsy/histopathology/verification/spectrum terms; `partial verification bias` + skin/dermatology/melanoma | 20, 20, top 15 | No full-cohort vs biopsied-patient evaluation comparison identified. Noted `arXiv:2612.26278` (DANN/OOD under label shift on ISIC 2019→PAD-UFES-20; distinct question). |
| Europe PMC (OA) | 2026-12-30 | `PAD-UFES-20` + biopsy/verification/spectrum (2025–2026); `ISIC 2020` + histopath*/biopsy + verification/spectrum/subset + AUROC/AUC | 28 (25 screened), 36 (25 screened) | Full text checked for `PMC13858329` (`doi:10.3390/diagnostics16233912`, 2026-11-21; HAM10000→ISIC 2020 protocol benchmark noting clinical/follow-up benign labels as a limitation, no full-vs-biopsied comparison). No overlapping comparison found. |
| PubMed E-utilities | 2026-12-30 | `"PAD-UFES-20"[all] AND (biopsy[tiab] OR "verification bias"[tiab] OR spectrum[tiab])` for 2026-12-01 to 2027-01-01 | 0 | No newly indexed overlapping study. |
| Citation audit | 2026-12-30 | CrossRef/OpenAlex metadata + full-text PDF verification (10/16 paper refs via PMC/arXiv/institutional OA) + PubMed abstracts (6/16 paywalled refs) + web checks (2 datasets) | 18/18 refs | All 18 references confirmed real (0 fabricated). DINOv2 (`ref-11`) updated to TMLR 2024 (`https://openreview.net/forum?id=a68SUt6zFt`). |


### Table S11.1. Post-protocol analysis: gaps and paired differences for Arms A, S and C (every cell)

All images contribute to patient scores, averaged over the ten patient-level partitions; for Arm S, draws within each partition (10; 20 were planned, cut via a pre-written timing rule before any AUROC was printed, saved or seen) are first averaged, then averaged across partitions. Gap = AUROC on all patients − AUROC on the 783 biopsied patients. Paired differences are computed within each bootstrap draw (seed 20261220, 5,000 draws); gaps and CIs use four decimal places.

| Feature set | Pooling | Estimand | Point | CI low | CI high | Bootstrap draws used | Draws dropped |
|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Gap, Arm A (A − A-restricted) | 0.1020 | 0.0744 | 0.1335 | 5000 | 0 |
| DINOv2-B/14 reference | Max | Gap, Arm S (size-matched training control) | 0.0983 | 0.0709 | 0.1283 | 5000 | 0 |
| DINOv2-B/14 reference | Max | Gap, Arm C (like-for-like) | 0.0332 | 0.0031 | 0.0657 | 5000 | 0 |
| DINOv2-B/14 reference | Max | Paired difference: gap A − gap C | 0.0688 | 0.0459 | 0.0918 | 5000 | 0 |
| DINOv2-B/14 reference | Max | Paired difference: gap A − gap S | 0.0038 | −0.0065 | 0.0139 | 5000 | 0 |
| DINOv2-B/14 reference | Max | Paired difference: gap S − gap C | 0.0651 | 0.0468 | 0.0836 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Gap, Arm A (A − A-restricted) | 0.1059 | 0.0754 | 0.1379 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Gap, Arm S (size-matched training control) | 0.0927 | 0.0632 | 0.1243 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Gap, Arm C (like-for-like) | 0.0132 | −0.0185 | 0.0463 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Paired difference: gap A − gap C | 0.0927 | 0.0688 | 0.1181 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Paired difference: gap A − gap S | 0.0131 | 0.0019 | 0.0250 | 5000 | 0 |
| DINOv2-B/14 reference | Mean | Paired difference: gap S − gap C | 0.0796 | 0.0597 | 0.1003 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Gap, Arm A (A − A-restricted) | 0.1193 | 0.0913 | 0.1509 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Gap, Arm S (size-matched training control) | 0.1191 | 0.0910 | 0.1501 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Gap, Arm C (like-for-like) | 0.0453 | 0.0165 | 0.0780 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Paired difference: gap A − gap C | 0.0740 | 0.0488 | 0.0996 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Paired difference: gap A − gap S | 0.0002 | −0.0117 | 0.0122 | 5000 | 0 |
| CLIP ViT-B/16 | Max | Paired difference: gap S − gap C | 0.0738 | 0.0518 | 0.0962 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Gap, Arm A (A − A-restricted) | 0.1219 | 0.0904 | 0.1554 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Gap, Arm S (size-matched training control) | 0.1181 | 0.0858 | 0.1515 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Gap, Arm C (like-for-like) | 0.0365 | 0.0040 | 0.0721 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Paired difference: gap A − gap C | 0.0854 | 0.0603 | 0.1108 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Paired difference: gap A − gap S | 0.0038 | −0.0090 | 0.0162 | 5000 | 0 |
| CLIP ViT-B/16 | Mean | Paired difference: gap S − gap C | 0.0816 | 0.0594 | 0.1048 | 5000 | 0 |
| ConvNeXt-Base | Max | Gap, Arm A (A − A-restricted) | 0.1181 | 0.0881 | 0.1503 | 5000 | 0 |
| ConvNeXt-Base | Max | Gap, Arm S (size-matched training control) | 0.1182 | 0.0885 | 0.1514 | 5000 | 0 |
| ConvNeXt-Base | Max | Gap, Arm C (like-for-like) | 0.0607 | 0.0303 | 0.0953 | 5000 | 0 |
| ConvNeXt-Base | Max | Paired difference: gap A − gap C | 0.0574 | 0.0361 | 0.0778 | 5000 | 0 |
| ConvNeXt-Base | Max | Paired difference: gap A − gap S | −0.0001 | −0.0117 | 0.0113 | 5000 | 0 |
| ConvNeXt-Base | Max | Paired difference: gap S − gap C | 0.0576 | 0.0403 | 0.0748 | 5000 | 0 |
| ConvNeXt-Base | Mean | Gap, Arm A (A − A-restricted) | 0.1260 | 0.0927 | 0.1623 | 5000 | 0 |
| ConvNeXt-Base | Mean | Gap, Arm S (size-matched training control) | 0.1180 | 0.0847 | 0.1531 | 5000 | 0 |
| ConvNeXt-Base | Mean | Gap, Arm C (like-for-like) | 0.0508 | 0.0177 | 0.0859 | 5000 | 0 |
| ConvNeXt-Base | Mean | Paired difference: gap A − gap C | 0.0752 | 0.0546 | 0.0963 | 5000 | 0 |
| ConvNeXt-Base | Mean | Paired difference: gap A − gap S | 0.0080 | −0.0038 | 0.0194 | 5000 | 0 |
| ConvNeXt-Base | Mean | Paired difference: gap S − gap C | 0.0672 | 0.0486 | 0.0863 | 5000 | 0 |


### Table S11.2. Post-protocol analysis: AUROC over all patients, retained cohort and removed negatives, Arms A, S and C (every cell)

Values average the ten patient-level partitions (Arm S: the mean across partitions of the per-partition mean over draws); the 95% CI is from the protocol bootstrap. For every arm, retained-negative AUROC equals the restricted-cohort AUROC by definition; the 590 negative patients without biopsy make up the removed negatives.

| Feature set | Pooling | Arm | Quantity | AUROC | CI low | CI high |
|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | Arm A | All patients (1,373): positives vs all negatives | 0.913 | 0.898 | 0.927 |
| DINOv2-B/14 reference | Max | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.811 | 0.772 | 0.847 |
| DINOv2-B/14 reference | Max | Arm A | Positives vs removed negatives (590) | 0.937 | 0.924 | 0.949 |
| DINOv2-B/14 reference | Max | Arm S | All patients (1,373): positives vs all negatives | 0.881 | 0.865 | 0.896 |
| DINOv2-B/14 reference | Max | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.783 | 0.745 | 0.818 |
| DINOv2-B/14 reference | Max | Arm S | Positives vs removed negatives (590) | 0.904 | 0.889 | 0.919 |
| DINOv2-B/14 reference | Max | Arm C | All patients (1,373): positives vs all negatives | 0.825 | 0.805 | 0.846 |
| DINOv2-B/14 reference | Max | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.792 | 0.752 | 0.829 |
| DINOv2-B/14 reference | Max | Arm C | Positives vs removed negatives (590) | 0.833 | 0.812 | 0.854 |
| DINOv2-B/14 reference | Mean | Arm A | All patients (1,373): positives vs all negatives | 0.902 | 0.887 | 0.917 |
| DINOv2-B/14 reference | Mean | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.797 | 0.756 | 0.835 |
| DINOv2-B/14 reference | Mean | Arm A | Positives vs removed negatives (590) | 0.928 | 0.913 | 0.941 |
| DINOv2-B/14 reference | Mean | Arm S | All patients (1,373): positives vs all negatives | 0.861 | 0.843 | 0.878 |
| DINOv2-B/14 reference | Mean | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.768 | 0.729 | 0.806 |
| DINOv2-B/14 reference | Mean | Arm S | Positives vs removed negatives (590) | 0.883 | 0.866 | 0.899 |
| DINOv2-B/14 reference | Mean | Arm C | All patients (1,373): positives vs all negatives | 0.808 | 0.786 | 0.829 |
| DINOv2-B/14 reference | Mean | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.795 | 0.754 | 0.833 |
| DINOv2-B/14 reference | Mean | Arm C | Positives vs removed negatives (590) | 0.811 | 0.788 | 0.833 |
| CLIP ViT-B/16 | Max | Arm A | All patients (1,373): positives vs all negatives | 0.919 | 0.905 | 0.933 |
| CLIP ViT-B/16 | Max | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.800 | 0.760 | 0.838 |
| CLIP ViT-B/16 | Max | Arm A | Positives vs removed negatives (590) | 0.948 | 0.936 | 0.959 |
| CLIP ViT-B/16 | Max | Arm S | All patients (1,373): positives vs all negatives | 0.901 | 0.885 | 0.915 |
| CLIP ViT-B/16 | Max | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.781 | 0.742 | 0.819 |
| CLIP ViT-B/16 | Max | Arm S | Positives vs removed negatives (590) | 0.929 | 0.916 | 0.942 |
| CLIP ViT-B/16 | Max | Arm C | All patients (1,373): positives vs all negatives | 0.847 | 0.827 | 0.866 |
| CLIP ViT-B/16 | Max | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.801 | 0.761 | 0.839 |
| CLIP ViT-B/16 | Max | Arm C | Positives vs removed negatives (590) | 0.857 | 0.838 | 0.877 |
| CLIP ViT-B/16 | Mean | Arm A | All patients (1,373): positives vs all negatives | 0.909 | 0.893 | 0.923 |
| CLIP ViT-B/16 | Mean | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.787 | 0.744 | 0.828 |
| CLIP ViT-B/16 | Mean | Arm A | Positives vs removed negatives (590) | 0.938 | 0.925 | 0.950 |
| CLIP ViT-B/16 | Mean | Arm S | All patients (1,373): positives vs all negatives | 0.881 | 0.863 | 0.897 |
| CLIP ViT-B/16 | Mean | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.762 | 0.720 | 0.804 |
| CLIP ViT-B/16 | Mean | Arm S | Positives vs removed negatives (590) | 0.909 | 0.893 | 0.923 |
| CLIP ViT-B/16 | Mean | Arm C | All patients (1,373): positives vs all negatives | 0.820 | 0.798 | 0.840 |
| CLIP ViT-B/16 | Mean | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.783 | 0.740 | 0.824 |
| CLIP ViT-B/16 | Mean | Arm C | Positives vs removed negatives (590) | 0.828 | 0.806 | 0.850 |
| ConvNeXt-Base | Max | Arm A | All patients (1,373): positives vs all negatives | 0.916 | 0.900 | 0.930 |
| ConvNeXt-Base | Max | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.797 | 0.757 | 0.836 |
| ConvNeXt-Base | Max | Arm A | Positives vs removed negatives (590) | 0.944 | 0.931 | 0.956 |
| ConvNeXt-Base | Max | Arm S | All patients (1,373): positives vs all negatives | 0.900 | 0.885 | 0.915 |
| ConvNeXt-Base | Max | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.782 | 0.742 | 0.819 |
| ConvNeXt-Base | Max | Arm S | Positives vs removed negatives (590) | 0.928 | 0.914 | 0.942 |
| ConvNeXt-Base | Max | Arm C | All patients (1,373): positives vs all negatives | 0.859 | 0.840 | 0.878 |
| ConvNeXt-Base | Max | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.798 | 0.756 | 0.838 |
| ConvNeXt-Base | Max | Arm C | Positives vs removed negatives (590) | 0.873 | 0.854 | 0.892 |
| ConvNeXt-Base | Mean | Arm A | All patients (1,373): positives vs all negatives | 0.904 | 0.888 | 0.920 |
| ConvNeXt-Base | Mean | Arm A | Positives vs retained negatives (restricted cohort, 783) | 0.778 | 0.733 | 0.820 |
| ConvNeXt-Base | Mean | Arm A | Positives vs removed negatives (590) | 0.934 | 0.920 | 0.947 |
| ConvNeXt-Base | Mean | Arm S | All patients (1,373): positives vs all negatives | 0.881 | 0.864 | 0.898 |
| ConvNeXt-Base | Mean | Arm S | Positives vs retained negatives (restricted cohort, 783) | 0.763 | 0.718 | 0.804 |
| ConvNeXt-Base | Mean | Arm S | Positives vs removed negatives (590) | 0.909 | 0.893 | 0.925 |
| ConvNeXt-Base | Mean | Arm C | All patients (1,373): positives vs all negatives | 0.835 | 0.814 | 0.856 |
| ConvNeXt-Base | Mean | Arm C | Positives vs retained negatives (restricted cohort, 783) | 0.785 | 0.741 | 0.826 |
| ConvNeXt-Base | Mean | Arm C | Positives vs removed negatives (590) | 0.847 | 0.826 | 0.868 |


### Table S11.3. Post-protocol analysis: realised training counts under Arms A, C and S

Values are means over the ten patient-level partitions of each partition's mean across the five outer folds (for Arm S, across the draws within a partition); non-integer values are thus expected. Image columns count only images of negative patients and exclude benign images of positive patients (about 135 per fold under Arm A, 54 per fold under Arms C and S; over all negative-labelled training images, means are roughly 967, 202 and 214 per fold for Arms A, C and S). Proportions are given to three decimal places.

| Arm | Training patients | Positive patients | Negative patients | Images of negative patients | Negative patients with no biopsied image | Images of those patients | Share of negative patients with no biopsied image | Share of negative-patient images from those patients |
|---|---|---|---|---|---|---|---|---|
| Arm A | 1098.400 | 514.400 | 584.000 | 832.000 | 472.000 | 656.000 | 0.808 | 0.788 |
| Arm C | 626.400 | 514.400 | 112.000 | 148.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Arm S | 626.400 | 514.400 | 112.000 | 159.448 | 90.510 | 125.738 | 0.808 | 0.789 |


### Table S11.4. Post-protocol analysis: an alternate Arm C form (AUROC(C, all images) − AUROC(C, biopsied images only))

This form was absent from the protocol. It was the first Arm C form we planned afterwards (Table S6, entry 8): AUROC(C, all images, 1,373 patients) minus AUROC(C, biopsied images only, 783 patients). The like-for-like Arm C gap in Table S11.1 uses all images of the 783 biopsied patients for both terms; this alternative form also changes which images among biopsied patients are scored. Within each bootstrap draw, the paired difference is the Arm A gap minus this Arm C form. Gaps are shown to four decimal places; every value comes from post-protocol analysis.

| Feature set | Pooling | AUROC C: all patients | AUROC C: biopsied images only | Δ<sub>select</sub>, first planned Arm C form | CI low | CI high | Paired difference: A gap minus this C form | CI low | CI high |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reference | Max | 0.825 | 0.808 | 0.0176 | −0.0106 | 0.0484 | 0.0845 | 0.0607 | 0.1104 |
| DINOv2-B/14 reference | Mean | 0.808 | 0.803 | 0.0050 | −0.0262 | 0.0379 | 0.1009 | 0.0752 | 0.1280 |
| CLIP ViT-B/16 | Max | 0.847 | 0.814 | 0.0329 | 0.0054 | 0.0632 | 0.0865 | 0.0624 | 0.1116 |
| CLIP ViT-B/16 | Mean | 0.820 | 0.791 | 0.0290 | −0.0035 | 0.0636 | 0.0929 | 0.0653 | 0.1208 |
| ConvNeXt-Base | Max | 0.859 | 0.810 | 0.0493 | 0.0197 | 0.0830 | 0.0688 | 0.0492 | 0.0883 |
| ConvNeXt-Base | Mean | 0.835 | 0.788 | 0.0470 | 0.0131 | 0.0838 | 0.0790 | 0.0544 | 0.1036 |


### Table S11.5. Post-protocol analysis: biopsy-status probe among negative patients

Target: biopsy status, biopsied (140) vs not biopsied (590) among 730 negative patients; grouped five-fold CV at patient level, repeated across the ten partitions; L2 logistic regression using inner-CV lambda; Fitzpatrick fields excluded. AUROC is the mean over the ten partitions, with a 95% percentile bootstrap CI (seed 20261220, 5,000 draws).

| Feature set | Features | AUROC | CI low | CI high | Bootstrap draws used | Partitions above 0.5 |
|---|---|---|---|---|---|---|
| a. DINOv2-ref mean embedding | patient mean of the DINOv2-ref image embeddings (768) | 0.755 | 0.712 | 0.795 | 5000 | 10 |
| b. Image size only | patient mean image width, height and area in px (3) | 0.529 | 0.491 | 0.565 | 5000 | 9 |
| c. Region one-hot only | patient modal anatomical region one-hot (all metadata regions) | 0.526 | 0.484 | 0.567 | 5000 | 9 |
| d. Size plus region | concatenation of (b) and (c) | 0.529 | 0.498 | 0.558 | 5000 | 8 |
## ISIC 2020 replication

The selection and training-dependence analyses replicated on ISIC 2020 appear as Tables S12.1 to S12.10. Four arms are defined as follows: everyone served as training data for Arm A; Arm S drew from everyone the same count of negative patients as Arm C; Arm S-img equals Arm S with approximate matching added on negative-patient images; only biopsied images trained Arm C. A patient was assigned to a source by the most frequent archive attribution among their images; a single source can span multiple clinics. Having at least one biopsied image defines a biopsied patient; retained negatives are negative patients possessing such an image, whereas removed negatives possess none. Unless noted otherwise, estimates are averaged over the ten patient-level partitions, which each contributed 10 draws. Reported confidence intervals are patient-bootstrap percentile intervals (seed 20261220, 5000 draws). Rounding follows the policy at the head of this supplement: three decimal places apply to estimates; gaps, contrasts and their intervals get four, all half-up, with negative values carrying a true minus sign.


### Table S12.1. ISIC 2020 replication: gaps, paired differences and contrasts between training arms

Patient scores draw on all images and are averaged over the ten patient-level partitions; Arm S and Arm S-img values are means across partitions of the per-partition mean over draws. Gap = AUROC on all patients − AUROC on biopsied patients (those having at least one biopsied image). Paired differences and training contrasts are computed within bootstrap draws (seed 20261220, 5000 draws); four decimal places apply to gaps and intervals. Each partition supplied 10 draws.

| Encoder | Pooling | Estimand | Point | CI low | CI high |
|---|---|---|---|---|---|
| DINOv2 | maximum | Gap, Arm A | 0.0731 | 0.0538 | 0.0922 |
| DINOv2 | maximum | Gap, Arm S | 0.0475 | 0.0293 | 0.0659 |
| DINOv2 | maximum | Gap, Arm S-img | 0.0467 | 0.0283 | 0.0653 |
| DINOv2 | maximum | Gap, Arm C | −0.0633 | −0.0828 | −0.0441 |
| DINOv2 | maximum | Paired difference: gap S-img − gap C | 0.1100 | 0.0951 | 0.1257 |
| DINOv2 | maximum | Paired difference: gap A − gap C | 0.1363 | 0.1187 | 0.1549 |
| DINOv2 | maximum | Paired difference: gap A − gap S | 0.0255 | 0.0205 | 0.0309 |
| DINOv2 | maximum | Paired difference: gap S − gap C | 0.1108 | 0.0964 | 0.1266 |
| DINOv2 | maximum | Paired difference: gap A − gap S-img | 0.0263 | 0.0165 | 0.0364 |
| DINOv2 | maximum | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | −0.0212 | −0.0435 | 0.0012 |
| DINOv2 | maximum | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0636 | −0.0908 | −0.0383 |
| DINOv2 | mean | Gap, Arm A | 0.0116 | −0.0077 | 0.0307 |
| DINOv2 | mean | Gap, Arm S | −0.0261 | −0.0464 | −0.0064 |
| DINOv2 | mean | Gap, Arm S-img | −0.0287 | −0.0487 | −0.0096 |
| DINOv2 | mean | Gap, Arm C | −0.1145 | −0.1363 | −0.0940 |
| DINOv2 | mean | Paired difference: gap S-img − gap C | 0.0858 | 0.0733 | 0.0989 |
| DINOv2 | mean | Paired difference: gap A − gap C | 0.1261 | 0.1106 | 0.1430 |
| DINOv2 | mean | Paired difference: gap A − gap S | 0.0376 | 0.0304 | 0.0456 |
| DINOv2 | mean | Paired difference: gap S − gap C | 0.0885 | 0.0767 | 0.1011 |
| DINOv2 | mean | Paired difference: gap A − gap S-img | 0.0403 | 0.0316 | 0.0497 |
| DINOv2 | mean | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | 0.0442 | 0.0180 | 0.0703 |
| DINOv2 | mean | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0556 | −0.0856 | −0.0269 |
| CLIP | maximum | Gap, Arm A | 0.0668 | 0.0482 | 0.0858 |
| CLIP | maximum | Gap, Arm S | 0.0451 | 0.0273 | 0.0630 |
| CLIP | maximum | Gap, Arm S-img | 0.0292 | 0.0118 | 0.0463 |
| CLIP | maximum | Gap, Arm C | −0.0939 | −0.1144 | −0.0747 |
| CLIP | maximum | Paired difference: gap S-img − gap C | 0.1231 | 0.1081 | 0.1394 |
| CLIP | maximum | Paired difference: gap A − gap C | 0.1607 | 0.1409 | 0.1816 |
| CLIP | maximum | Paired difference: gap A − gap S | 0.0217 | 0.0167 | 0.0269 |
| CLIP | maximum | Paired difference: gap S − gap C | 0.1390 | 0.1216 | 0.1572 |
| CLIP | maximum | Paired difference: gap A − gap S-img | 0.0376 | 0.0269 | 0.0486 |
| CLIP | maximum | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | 0.0000 | −0.0216 | 0.0229 |
| CLIP | maximum | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0702 | −0.1020 | −0.0401 |
| CLIP | mean | Gap, Arm A | 0.0039 | −0.0151 | 0.0226 |
| CLIP | mean | Gap, Arm S | −0.0236 | −0.0435 | −0.0038 |
| CLIP | mean | Gap, Arm S-img | −0.0321 | −0.0514 | −0.0130 |
| CLIP | mean | Gap, Arm C | −0.1485 | −0.1717 | −0.1270 |
| CLIP | mean | Paired difference: gap S-img − gap C | 0.1164 | 0.1021 | 0.1321 |
| CLIP | mean | Paired difference: gap A − gap C | 0.1524 | 0.1347 | 0.1714 |
| CLIP | mean | Paired difference: gap A − gap S | 0.0275 | 0.0205 | 0.0349 |
| CLIP | mean | Paired difference: gap S − gap C | 0.1249 | 0.1096 | 0.1415 |
| CLIP | mean | Paired difference: gap A − gap S-img | 0.0360 | 0.0276 | 0.0451 |
| CLIP | mean | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | 0.0623 | 0.0375 | 0.0891 |
| CLIP | mean | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0583 | −0.0932 | −0.0248 |
| ConvNeXt | maximum | Gap, Arm A | 0.0754 | 0.0563 | 0.0951 |
| ConvNeXt | maximum | Gap, Arm S | 0.0518 | 0.0335 | 0.0699 |
| ConvNeXt | maximum | Gap, Arm S-img | 0.0453 | 0.0279 | 0.0629 |
| ConvNeXt | maximum | Gap, Arm C | −0.0531 | −0.0722 | −0.0343 |
| ConvNeXt | maximum | Paired difference: gap S-img − gap C | 0.0985 | 0.0851 | 0.1122 |
| ConvNeXt | maximum | Paired difference: gap A − gap C | 0.1285 | 0.1104 | 0.1472 |
| ConvNeXt | maximum | Paired difference: gap A − gap S | 0.0236 | 0.0175 | 0.0300 |
| ConvNeXt | maximum | Paired difference: gap S − gap C | 0.1049 | 0.0897 | 0.1199 |
| ConvNeXt | maximum | Paired difference: gap A − gap S-img | 0.0301 | 0.0199 | 0.0401 |
| ConvNeXt | maximum | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | −0.0234 | −0.0467 | 0.0000 |
| ConvNeXt | maximum | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0591 | −0.0872 | −0.0324 |
| ConvNeXt | mean | Gap, Arm A | 0.0149 | −0.0043 | 0.0342 |
| ConvNeXt | mean | Gap, Arm S | −0.0189 | −0.0392 | 0.0009 |
| ConvNeXt | mean | Gap, Arm S-img | −0.0255 | −0.0452 | −0.0066 |
| ConvNeXt | mean | Gap, Arm C | −0.1147 | −0.1372 | −0.0938 |
| ConvNeXt | mean | Paired difference: gap S-img − gap C | 0.0892 | 0.0769 | 0.1017 |
| ConvNeXt | mean | Paired difference: gap A − gap C | 0.1296 | 0.1130 | 0.1466 |
| ConvNeXt | mean | Paired difference: gap A − gap S | 0.0338 | 0.0250 | 0.0424 |
| ConvNeXt | mean | Paired difference: gap S − gap C | 0.0958 | 0.0840 | 0.1085 |
| ConvNeXt | mean | Paired difference: gap A − gap S-img | 0.0405 | 0.0310 | 0.0505 |
| ConvNeXt | mean | Δ<sub>images</sub> = AUROC(Arm A, retained) − AUROC(Arm B) | 0.0416 | 0.0160 | 0.0670 |
| ConvNeXt | mean | Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C, biopsied images only) | −0.0569 | −0.0893 | −0.0263 |


### Table S12.2. ISIC 2020 replication: AUROC on everyone, against retained and removed negatives, and on biopsied images from biopsied patients

Means span the ten patient-level partitions (Arms S and S-img: the mean across partitions of the per-partition mean over 10 draws), with 95% confidence intervals from the patient bootstrap. Retained negatives are negative patients having at least one biopsied image; removed negatives have none (1141 patients). Arms B and C (biopsied images only) score only biopsied images from biopsied patients (those with at least one such image).

| Encoder | Pooling | Arm | Quantity | AUROC | CI low | CI high |
|---|---|---|---|---|---|---|
| DINOv2 | maximum | Arm A | All patients: positives vs all negatives | 0.775 | 0.752 | 0.798 |
| DINOv2 | maximum | Arm A | Positives vs retained negatives | 0.702 | 0.670 | 0.734 |
| DINOv2 | maximum | Arm A | Positives vs removed negatives | 0.806 | 0.783 | 0.828 |
| DINOv2 | maximum | Arm S | All patients: positives vs all negatives | 0.768 | 0.746 | 0.791 |
| DINOv2 | maximum | Arm S | Positives vs retained negatives | 0.721 | 0.690 | 0.751 |
| DINOv2 | maximum | Arm S | Positives vs removed negatives | 0.788 | 0.765 | 0.811 |
| DINOv2 | maximum | Arm S-img | All patients: positives vs all negatives | 0.760 | 0.738 | 0.782 |
| DINOv2 | maximum | Arm S-img | Positives vs retained negatives | 0.714 | 0.683 | 0.745 |
| DINOv2 | maximum | Arm S-img | Positives vs removed negatives | 0.780 | 0.757 | 0.802 |
| DINOv2 | maximum | Arm C | All patients: positives vs all negatives | 0.682 | 0.655 | 0.707 |
| DINOv2 | maximum | Arm C | Positives vs retained negatives | 0.745 | 0.714 | 0.774 |
| DINOv2 | maximum | Arm C | Positives vs removed negatives | 0.655 | 0.627 | 0.683 |
| DINOv2 | maximum | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.723 | 0.691 | 0.755 |
| DINOv2 | maximum | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.787 | 0.759 | 0.816 |
| DINOv2 | mean | Arm A | All patients: positives vs all negatives | 0.763 | 0.739 | 0.787 |
| DINOv2 | mean | Arm A | Positives vs retained negatives | 0.751 | 0.720 | 0.782 |
| DINOv2 | mean | Arm A | Positives vs removed negatives | 0.768 | 0.742 | 0.792 |
| DINOv2 | mean | Arm S | All patients: positives vs all negatives | 0.741 | 0.716 | 0.765 |
| DINOv2 | mean | Arm S | Positives vs retained negatives | 0.767 | 0.736 | 0.798 |
| DINOv2 | mean | Arm S | Positives vs removed negatives | 0.730 | 0.703 | 0.757 |
| DINOv2 | mean | Arm S-img | All patients: positives vs all negatives | 0.749 | 0.724 | 0.773 |
| DINOv2 | mean | Arm S-img | Positives vs retained negatives | 0.778 | 0.747 | 0.808 |
| DINOv2 | mean | Arm S-img | Positives vs removed negatives | 0.737 | 0.710 | 0.762 |
| DINOv2 | mean | Arm C | All patients: positives vs all negatives | 0.659 | 0.631 | 0.685 |
| DINOv2 | mean | Arm C | Positives vs retained negatives | 0.773 | 0.743 | 0.803 |
| DINOv2 | mean | Arm C | Positives vs removed negatives | 0.611 | 0.581 | 0.641 |
| DINOv2 | mean | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.707 | 0.675 | 0.739 |
| DINOv2 | mean | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.763 | 0.732 | 0.793 |
| CLIP | maximum | Arm A | All patients: positives vs all negatives | 0.775 | 0.751 | 0.798 |
| CLIP | maximum | Arm A | Positives vs retained negatives | 0.708 | 0.676 | 0.740 |
| CLIP | maximum | Arm A | Positives vs removed negatives | 0.803 | 0.779 | 0.826 |
| CLIP | maximum | Arm S | All patients: positives vs all negatives | 0.772 | 0.749 | 0.794 |
| CLIP | maximum | Arm S | Positives vs retained negatives | 0.727 | 0.697 | 0.758 |
| CLIP | maximum | Arm S | Positives vs removed negatives | 0.791 | 0.767 | 0.813 |
| CLIP | maximum | Arm S-img | All patients: positives vs all negatives | 0.748 | 0.726 | 0.770 |
| CLIP | maximum | Arm S-img | Positives vs retained negatives | 0.719 | 0.690 | 0.748 |
| CLIP | maximum | Arm S-img | Positives vs removed negatives | 0.760 | 0.737 | 0.782 |
| CLIP | maximum | Arm C | All patients: positives vs all negatives | 0.647 | 0.618 | 0.674 |
| CLIP | maximum | Arm C | Positives vs retained negatives | 0.741 | 0.709 | 0.772 |
| CLIP | maximum | Arm C | Positives vs removed negatives | 0.608 | 0.577 | 0.637 |
| CLIP | maximum | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.708 | 0.674 | 0.741 |
| CLIP | maximum | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.778 | 0.750 | 0.807 |
| CLIP | mean | Arm A | All patients: positives vs all negatives | 0.762 | 0.737 | 0.786 |
| CLIP | mean | Arm A | Positives vs retained negatives | 0.758 | 0.727 | 0.788 |
| CLIP | mean | Arm A | Positives vs removed negatives | 0.763 | 0.738 | 0.788 |
| CLIP | mean | Arm S | All patients: positives vs all negatives | 0.746 | 0.720 | 0.770 |
| CLIP | mean | Arm S | Positives vs retained negatives | 0.769 | 0.739 | 0.799 |
| CLIP | mean | Arm S | Positives vs removed negatives | 0.736 | 0.708 | 0.762 |
| CLIP | mean | Arm S-img | All patients: positives vs all negatives | 0.738 | 0.713 | 0.762 |
| CLIP | mean | Arm S-img | Positives vs retained negatives | 0.770 | 0.741 | 0.800 |
| CLIP | mean | Arm S-img | Positives vs removed negatives | 0.725 | 0.698 | 0.750 |
| CLIP | mean | Arm C | All patients: positives vs all negatives | 0.611 | 0.583 | 0.638 |
| CLIP | mean | Arm C | Positives vs retained negatives | 0.760 | 0.729 | 0.790 |
| CLIP | mean | Arm C | Positives vs removed negatives | 0.549 | 0.518 | 0.579 |
| CLIP | mean | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.695 | 0.662 | 0.728 |
| CLIP | mean | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.754 | 0.723 | 0.784 |
| ConvNeXt | maximum | Arm A | All patients: positives vs all negatives | 0.788 | 0.765 | 0.810 |
| ConvNeXt | maximum | Arm A | Positives vs retained negatives | 0.713 | 0.681 | 0.745 |
| ConvNeXt | maximum | Arm A | Positives vs removed negatives | 0.820 | 0.797 | 0.841 |
| ConvNeXt | maximum | Arm S | All patients: positives vs all negatives | 0.784 | 0.761 | 0.805 |
| ConvNeXt | maximum | Arm S | Positives vs retained negatives | 0.732 | 0.701 | 0.763 |
| ConvNeXt | maximum | Arm S | Positives vs removed negatives | 0.805 | 0.783 | 0.827 |
| ConvNeXt | maximum | Arm S-img | All patients: positives vs all negatives | 0.758 | 0.737 | 0.779 |
| ConvNeXt | maximum | Arm S-img | Positives vs retained negatives | 0.713 | 0.684 | 0.741 |
| ConvNeXt | maximum | Arm S-img | Positives vs removed negatives | 0.777 | 0.755 | 0.799 |
| ConvNeXt | maximum | Arm C | All patients: positives vs all negatives | 0.687 | 0.661 | 0.713 |
| ConvNeXt | maximum | Arm C | Positives vs retained negatives | 0.740 | 0.710 | 0.771 |
| ConvNeXt | maximum | Arm C | Positives vs removed negatives | 0.665 | 0.637 | 0.693 |
| ConvNeXt | maximum | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.736 | 0.705 | 0.768 |
| ConvNeXt | maximum | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.795 | 0.767 | 0.823 |
| ConvNeXt | mean | Arm A | All patients: positives vs all negatives | 0.774 | 0.751 | 0.796 |
| ConvNeXt | mean | Arm A | Positives vs retained negatives | 0.759 | 0.729 | 0.789 |
| ConvNeXt | mean | Arm A | Positives vs removed negatives | 0.780 | 0.756 | 0.803 |
| ConvNeXt | mean | Arm S | All patients: positives vs all negatives | 0.754 | 0.729 | 0.778 |
| ConvNeXt | mean | Arm S | Positives vs retained negatives | 0.773 | 0.742 | 0.803 |
| ConvNeXt | mean | Arm S | Positives vs removed negatives | 0.746 | 0.719 | 0.772 |
| ConvNeXt | mean | Arm S-img | All patients: positives vs all negatives | 0.740 | 0.715 | 0.763 |
| ConvNeXt | mean | Arm S-img | Positives vs retained negatives | 0.765 | 0.735 | 0.796 |
| ConvNeXt | mean | Arm S-img | Positives vs removed negatives | 0.729 | 0.702 | 0.754 |
| ConvNeXt | mean | Arm C | All patients: positives vs all negatives | 0.643 | 0.615 | 0.670 |
| ConvNeXt | mean | Arm C | Positives vs retained negatives | 0.758 | 0.726 | 0.788 |
| ConvNeXt | mean | Arm C | Positives vs removed negatives | 0.595 | 0.565 | 0.624 |
| ConvNeXt | mean | Arm B | Positives vs retained negatives, biopsied images only (Arm A models) | 0.717 | 0.686 | 0.748 |
| ConvNeXt | mean | Arm C, biopsied images only | Positives vs retained negatives, biopsied images only (Arm C models) | 0.774 | 0.744 | 0.804 |


### Table S12.3. ISIC 2020 replication: analysis restricted to the same source

Same-source analysis: AUROC computed over positive-negative patient pairs drawn within one source, all such pairs pooled. AUROCs have three decimal places; same-source gaps and their intervals four.

| Encoder | Pooling | Estimand | Point | CI low | CI high |
|---|---|---|---|---|---|
| DINOv2 | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.729 | 0.701 | 0.756 |
| DINOv2 | maximum | Same-source AUROC: positives vs retained negatives, Arm A | 0.708 | 0.669 | 0.744 |
| DINOv2 | maximum | Same-source gap, Arm A | 0.0210 | −0.0025 | 0.0449 |
| DINOv2 | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.720 | 0.693 | 0.746 |
| DINOv2 | maximum | Same-source AUROC: positives vs retained negatives, Arm S | 0.707 | 0.670 | 0.743 |
| DINOv2 | maximum | Same-source gap, Arm S | 0.0127 | −0.0096 | 0.0357 |
| DINOv2 | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.702 | 0.677 | 0.728 |
| DINOv2 | maximum | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.695 | 0.658 | 0.731 |
| DINOv2 | maximum | Same-source gap, Arm S-img | 0.0073 | −0.0154 | 0.0311 |
| DINOv2 | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.672 | 0.644 | 0.700 |
| DINOv2 | maximum | Same-source AUROC: positives vs retained negatives, Arm C | 0.697 | 0.659 | 0.733 |
| DINOv2 | maximum | Same-source gap, Arm C | −0.0249 | −0.0488 | −0.0013 |
| DINOv2 | maximum | Paired difference: same-source gap S-img − gap C | 0.0322 | 0.0155 | 0.0494 |
| DINOv2 | mean | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.738 | 0.710 | 0.765 |
| DINOv2 | mean | Same-source AUROC: positives vs retained negatives, Arm A | 0.754 | 0.715 | 0.790 |
| DINOv2 | mean | Same-source gap, Arm A | −0.0156 | −0.0387 | 0.0085 |
| DINOv2 | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.730 | 0.702 | 0.758 |
| DINOv2 | mean | Same-source AUROC: positives vs retained negatives, Arm S | 0.761 | 0.723 | 0.797 |
| DINOv2 | mean | Same-source gap, Arm S | −0.0304 | −0.0534 | −0.0070 |
| DINOv2 | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.711 | 0.682 | 0.739 |
| DINOv2 | mean | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.752 | 0.715 | 0.789 |
| DINOv2 | mean | Same-source gap, Arm S-img | −0.0413 | −0.0653 | −0.0175 |
| DINOv2 | mean | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.693 | 0.663 | 0.722 |
| DINOv2 | mean | Same-source AUROC: positives vs retained negatives, Arm C | 0.761 | 0.725 | 0.796 |
| DINOv2 | mean | Same-source gap, Arm C | −0.0681 | −0.0911 | −0.0455 |
| DINOv2 | mean | Paired difference: same-source gap S-img − gap C | 0.0268 | 0.0111 | 0.0432 |
| CLIP | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.722 | 0.693 | 0.750 |
| CLIP | maximum | Same-source AUROC: positives vs retained negatives, Arm A | 0.705 | 0.665 | 0.744 |
| CLIP | maximum | Same-source gap, Arm A | 0.0170 | −0.0083 | 0.0423 |
| CLIP | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.715 | 0.688 | 0.741 |
| CLIP | maximum | Same-source AUROC: positives vs retained negatives, Arm S | 0.697 | 0.660 | 0.735 |
| CLIP | maximum | Same-source gap, Arm S | 0.0175 | −0.0066 | 0.0406 |
| CLIP | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.683 | 0.657 | 0.710 |
| CLIP | maximum | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.674 | 0.638 | 0.711 |
| CLIP | maximum | Same-source gap, Arm S-img | 0.0091 | −0.0137 | 0.0316 |
| CLIP | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.654 | 0.625 | 0.684 |
| CLIP | maximum | Same-source AUROC: positives vs retained negatives, Arm C | 0.680 | 0.642 | 0.720 |
| CLIP | maximum | Same-source gap, Arm C | −0.0264 | −0.0506 | −0.0022 |
| CLIP | maximum | Paired difference: same-source gap S-img − gap C | 0.0354 | 0.0186 | 0.0534 |
| CLIP | mean | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.732 | 0.704 | 0.760 |
| CLIP | mean | Same-source AUROC: positives vs retained negatives, Arm A | 0.753 | 0.715 | 0.790 |
| CLIP | mean | Same-source gap, Arm A | −0.0206 | −0.0449 | 0.0026 |
| CLIP | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.725 | 0.697 | 0.753 |
| CLIP | mean | Same-source AUROC: positives vs retained negatives, Arm S | 0.753 | 0.714 | 0.789 |
| CLIP | mean | Same-source gap, Arm S | −0.0271 | −0.0509 | −0.0032 |
| CLIP | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.686 | 0.656 | 0.715 |
| CLIP | mean | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.740 | 0.702 | 0.776 |
| CLIP | mean | Same-source gap, Arm S-img | −0.0542 | −0.0788 | −0.0297 |
| CLIP | mean | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.642 | 0.610 | 0.674 |
| CLIP | mean | Same-source AUROC: positives vs retained negatives, Arm C | 0.743 | 0.706 | 0.779 |
| CLIP | mean | Same-source gap, Arm C | −0.1006 | −0.1257 | −0.0768 |
| CLIP | mean | Paired difference: same-source gap S-img − gap C | 0.0464 | 0.0306 | 0.0627 |
| ConvNeXt | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.743 | 0.716 | 0.769 |
| ConvNeXt | maximum | Same-source AUROC: positives vs retained negatives, Arm A | 0.705 | 0.667 | 0.743 |
| ConvNeXt | maximum | Same-source gap, Arm A | 0.0379 | 0.0141 | 0.0632 |
| ConvNeXt | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.742 | 0.716 | 0.768 |
| ConvNeXt | maximum | Same-source AUROC: positives vs retained negatives, Arm S | 0.716 | 0.677 | 0.752 |
| ConvNeXt | maximum | Same-source gap, Arm S | 0.0266 | 0.0036 | 0.0502 |
| ConvNeXt | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.707 | 0.682 | 0.731 |
| ConvNeXt | maximum | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.686 | 0.651 | 0.720 |
| ConvNeXt | maximum | Same-source gap, Arm S-img | 0.0209 | −0.0006 | 0.0434 |
| ConvNeXt | maximum | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.687 | 0.659 | 0.715 |
| ConvNeXt | maximum | Same-source AUROC: positives vs retained negatives, Arm C | 0.710 | 0.673 | 0.746 |
| ConvNeXt | maximum | Same-source gap, Arm C | −0.0234 | −0.0462 | 0.0008 |
| ConvNeXt | maximum | Paired difference: same-source gap S-img − gap C | 0.0443 | 0.0296 | 0.0601 |
| ConvNeXt | mean | Same-source AUROC, all patients: positives vs all negatives, Arm A | 0.746 | 0.720 | 0.773 |
| ConvNeXt | mean | Same-source AUROC: positives vs retained negatives, Arm A | 0.759 | 0.722 | 0.794 |
| ConvNeXt | mean | Same-source gap, Arm A | −0.0124 | −0.0345 | 0.0103 |
| ConvNeXt | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S | 0.747 | 0.719 | 0.775 |
| ConvNeXt | mean | Same-source AUROC: positives vs retained negatives, Arm S | 0.768 | 0.731 | 0.803 |
| ConvNeXt | mean | Same-source gap, Arm S | −0.0203 | −0.0435 | 0.0029 |
| ConvNeXt | mean | Same-source AUROC, all patients: positives vs all negatives, Arm S-img | 0.701 | 0.672 | 0.729 |
| ConvNeXt | mean | Same-source AUROC: positives vs retained negatives, Arm S-img | 0.742 | 0.705 | 0.778 |
| ConvNeXt | mean | Same-source gap, Arm S-img | −0.0414 | −0.0651 | −0.0175 |
| ConvNeXt | mean | Same-source AUROC, all patients: positives vs all negatives, Arm C | 0.673 | 0.642 | 0.704 |
| ConvNeXt | mean | Same-source AUROC: positives vs retained negatives, Arm C | 0.750 | 0.713 | 0.785 |
| ConvNeXt | mean | Same-source gap, Arm C | −0.0772 | −0.1012 | −0.0539 |
| ConvNeXt | mean | Paired difference: same-source gap S-img − gap C | 0.0357 | 0.0215 | 0.0505 |


### Table S12.4a. ISIC 2020 replication: bag size analysis

Bag size: AUROC from image count per patient alone, for all patients and by negative group, three decimal places.

| Quantity | AUROC |
|---|---|
| Images per patient alone, all patients | 0.500 |
| Images per patient alone, removed negatives | 0.557 |
| Images per patient alone, retained negatives | 0.364 |


### Table S12.4b. ISIC 2020 replication: images per patient, by group

Images per patient for each group: patient and image counts are integers; mean to three decimals, median to one decimal, minimum and maximum as integers.

| Group | Patients | Images | Mean | Median | Minimum | Maximum |
|---|---|---|---|---|---|---|
| Positive | 423 | 6712 | 15.868 | 12.0 | 3 | 115 |
| Retained negative | 476 | 10693 | 22.464 | 20.0 | 2 | 102 |
| Removed negative | 1141 | 14826 | 12.994 | 9.0 | 3 | 115 |
| All patients | 2040 | 32231 | 15.800 | 12.0 | 2 | 115 |


### Table S12.5a. ISIC 2020 replication: arm training counts

Realised training counts are means across the ten patient-level partitions; fractional values thus arise naturally. Shares are proportions to three decimal places; a patient without biopsy has no biopsied image.

| Arm | Training patients | Negative patients | Images from negative patients | Share of negative patients not biopsied |
|---|---|---|---|---|
| Arm A | 1632.000 | 1293.600 | 20415.200 | 0.706 |
| Arm C | 719.200 | 380.800 | 733.600 | 0.000 |
| Arm S | 719.200 | 380.800 | 6008.058 | 0.705 |
| Arm S-img | 719.200 | 380.800 | 708.648 | 0.705 |


### Table S12.5b. ISIC 2020 replication: fixed-cut-off operating points

Each patient's score was compared with the Arm A cut-off estimated for the outer fold and model combination of that patient. Sensitivity and specificity were calculated per partition and then averaged. The final column is the mean of fold-specific cut-offs.

| Encoder and pooling | Sensitivity | Specificity, all negatives | Specificity, retained negatives | Mean cut-off |
|---|---|---|---|---|
| DINOv2, maximum | 0.378 | 0.904 | 0.836 | 0.179 |
| DINOv2, mean | 0.366 | 0.901 | 0.882 | 0.057 |
| CLIP, maximum | 0.387 | 0.906 | 0.854 | 0.160 |
| CLIP, mean | 0.367 | 0.904 | 0.882 | 0.053 |
| ConvNeXt, maximum | 0.391 | 0.905 | 0.840 | 0.180 |
| ConvNeXt, mean | 0.363 | 0.898 | 0.873 | 0.054 |


### Table S12.6. ISIC 2020 replication: process for screening datasets

Aggregate counts from the archive API screened all 63 public ISIC Archive collections; other sources were covered by web searches, which were not systematic. Counts agree with the screening note dated 2026-12-29 (UTC). Decision text appears unchanged in quotation.

| Dataset | Images | Patient ids | Malignant (histopathology) | Benign (histopathology) | Decision |
|---|---|---|---|---|---|
| ISIC 2020 training | 33,126 | all images | 584 (584) | 32,539 (1,421) | Used |
| ISIC 2024 training | 401,059 | all images | 393 (393) | 400,552 (564) | Not used: part of it is reserved for other work by the author's project |
| HIBA Skin Lesions | not counted here | yes | - | - | Not used: reserved for other work by the author's project |
| HAM10000 | 11,720 | none in archive | 2,156 (2,156) | 9,415 (3,922) | Not used: no patient ids |
| BCN20000 | 18,946 | none in archive | 8,871 (7,510) | 7,831 (5,101) | Not used: no patient ids |
| MILK10k | 10,480 | none in archive | 7,268 (7,258) | 2,966 (2,576) | Not used: no patient ids |
| BrEaST breast ultrasound | 256 patients | one scan per patient | 98 | 154 | Not used: only 55 cases confirmed by follow-up |


### Table S12.7. ISIC 2020 replication: patients and images broken down by source

Patient and image counts for each source (short names), read from the archive attribution field. Retained negatives possess at least one biopsied image; removed negatives possess none. Counts are integers.

| Source | Patients | Images | Positive patients | Retained negative patients | Removed negative patients | Images of positive patients | Images of retained negative patients | Images of removed negative patients |
|---|---|---|---|---|---|---|---|---|
| Hospital Clínic de Barcelona | 356 | 7311 | 134 | 50 | 172 | 3237 | 1353 | 2721 |
| Memorial Sloan Kettering | 507 | 10633 | 148 | 257 | 102 | 2225 | 6430 | 1978 |
| Sydney Melanoma Diagnostic Centre | 441 | 1881 | 98 | 71 | 272 | 504 | 305 | 1072 |
| University of Queensland Diamantina Institute | 304 | 8032 | 9 | 68 | 227 | 327 | 2235 | 5470 |
| ViDIR/Medical University of Vienna | 432 | 4374 | 34 | 30 | 368 | 419 | 370 | 3585 |


### Table S12.8a. ISIC 2020 replication: analyses within the same image-count band and combined band plus source

Same image-count band: AUROC computed across positive-negative patient pairs whose members fall in one band of total images (2-5, 6-10, 11-20, 21-40, 41+), with all pairs pooled; identical for pairs matched on both band and source. Three decimal places apply to AUROCs; four to gaps and their intervals. Bootstrap draws lacking any eligible pair are dropped and counted.

| Encoder | Pooling | Estimand | Point | CI low | CI high |
|---|---|---|---|---|---|
| DINOv2 | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.767 | 0.743 | 0.792 |
| DINOv2 | maximum | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.675 | 0.639 | 0.711 |
| DINOv2 | maximum | Same image-count band: gap, Arm A | 0.0924 | 0.0676 | 0.1157 |
| DINOv2 | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.758 | 0.733 | 0.782 |
| DINOv2 | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.695 | 0.661 | 0.730 |
| DINOv2 | maximum | Same image-count band: gap, Arm S | 0.0625 | 0.0391 | 0.0852 |
| DINOv2 | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.750 | 0.726 | 0.773 |
| DINOv2 | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.706 | 0.672 | 0.740 |
| DINOv2 | maximum | Same image-count band: gap, Arm S-img | 0.0438 | 0.0203 | 0.0664 |
| DINOv2 | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.650 | 0.621 | 0.680 |
| DINOv2 | maximum | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.719 | 0.684 | 0.754 |
| DINOv2 | maximum | Same image-count band: gap, Arm C | −0.0690 | −0.0939 | −0.0444 |
| DINOv2 | maximum | Paired difference: same image-count band gap S-img − gap C | 0.1127 | 0.0939 | 0.1336 |
| DINOv2 | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.698 | 0.662 | 0.732 |
| DINOv2 | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.643 | 0.596 | 0.690 |
| DINOv2 | maximum | Same image-count band and source: gap, Arm A | 0.0551 | 0.0215 | 0.0876 |
| DINOv2 | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.684 | 0.649 | 0.718 |
| DINOv2 | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.646 | 0.602 | 0.690 |
| DINOv2 | maximum | Same image-count band and source: gap, Arm S | 0.0379 | 0.0059 | 0.0690 |
| DINOv2 | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.671 | 0.638 | 0.704 |
| DINOv2 | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.643 | 0.598 | 0.687 |
| DINOv2 | maximum | Same image-count band and source: gap, Arm S-img | 0.0284 | −0.0036 | 0.0603 |
| DINOv2 | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.603 | 0.566 | 0.641 |
| DINOv2 | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.652 | 0.608 | 0.695 |
| DINOv2 | maximum | Same image-count band and source: gap, Arm C | −0.0486 | −0.0816 | −0.0173 |
| DINOv2 | maximum | Paired difference: same image-count band and source gap S-img − gap C | 0.0769 | 0.0504 | 0.1051 |
| DINOv2 | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.781 | 0.755 | 0.805 |
| DINOv2 | mean | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.711 | 0.676 | 0.748 |
| DINOv2 | mean | Same image-count band: gap, Arm A | 0.0692 | 0.0452 | 0.0926 |
| DINOv2 | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.766 | 0.740 | 0.791 |
| DINOv2 | mean | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.730 | 0.695 | 0.767 |
| DINOv2 | mean | Same image-count band: gap, Arm S | 0.0358 | 0.0108 | 0.0596 |
| DINOv2 | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.762 | 0.736 | 0.787 |
| DINOv2 | mean | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.739 | 0.703 | 0.774 |
| DINOv2 | mean | Same image-count band: gap, Arm S-img | 0.0238 | −0.0002 | 0.0474 |
| DINOv2 | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.644 | 0.613 | 0.676 |
| DINOv2 | mean | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.729 | 0.693 | 0.765 |
| DINOv2 | mean | Same image-count band: gap, Arm C | −0.0846 | −0.1106 | −0.0605 |
| DINOv2 | mean | Paired difference: same image-count band gap S-img − gap C | 0.1083 | 0.0893 | 0.1287 |
| DINOv2 | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.704 | 0.668 | 0.738 |
| DINOv2 | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.653 | 0.606 | 0.700 |
| DINOv2 | mean | Same image-count band and source: gap, Arm A | 0.0508 | 0.0168 | 0.0829 |
| DINOv2 | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.695 | 0.658 | 0.731 |
| DINOv2 | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.667 | 0.622 | 0.711 |
| DINOv2 | mean | Same image-count band and source: gap, Arm S | 0.0280 | −0.0048 | 0.0589 |
| DINOv2 | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.681 | 0.646 | 0.716 |
| DINOv2 | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.659 | 0.614 | 0.703 |
| DINOv2 | mean | Same image-count band and source: gap, Arm S-img | 0.0226 | −0.0100 | 0.0536 |
| DINOv2 | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.614 | 0.574 | 0.656 |
| DINOv2 | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.674 | 0.631 | 0.717 |
| DINOv2 | mean | Same image-count band and source: gap, Arm C | −0.0594 | −0.0918 | −0.0291 |
| DINOv2 | mean | Paired difference: same image-count band and source gap S-img − gap C | 0.0820 | 0.0539 | 0.1113 |
| CLIP | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.767 | 0.741 | 0.791 |
| CLIP | maximum | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.676 | 0.639 | 0.714 |
| CLIP | maximum | Same image-count band: gap, Arm A | 0.0904 | 0.0659 | 0.1150 |
| CLIP | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.760 | 0.736 | 0.785 |
| CLIP | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.702 | 0.669 | 0.737 |
| CLIP | maximum | Same image-count band: gap, Arm S | 0.0581 | 0.0348 | 0.0810 |
| CLIP | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.737 | 0.712 | 0.760 |
| CLIP | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.715 | 0.683 | 0.747 |
| CLIP | maximum | Same image-count band: gap, Arm S-img | 0.0212 | −0.0013 | 0.0430 |
| CLIP | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.606 | 0.574 | 0.638 |
| CLIP | maximum | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.719 | 0.684 | 0.755 |
| CLIP | maximum | Same image-count band: gap, Arm C | −0.1127 | −0.1396 | −0.0877 |
| CLIP | maximum | Paired difference: same image-count band gap S-img − gap C | 0.1339 | 0.1139 | 0.1548 |
| CLIP | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.696 | 0.659 | 0.732 |
| CLIP | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.641 | 0.594 | 0.691 |
| CLIP | maximum | Same image-count band and source: gap, Arm A | 0.0550 | 0.0211 | 0.0886 |
| CLIP | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.686 | 0.650 | 0.720 |
| CLIP | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.643 | 0.598 | 0.688 |
| CLIP | maximum | Same image-count band and source: gap, Arm S | 0.0426 | 0.0109 | 0.0727 |
| CLIP | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.661 | 0.626 | 0.694 |
| CLIP | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.635 | 0.592 | 0.677 |
| CLIP | maximum | Same image-count band and source: gap, Arm S-img | 0.0263 | −0.0035 | 0.0553 |
| CLIP | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.594 | 0.555 | 0.633 |
| CLIP | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.646 | 0.603 | 0.691 |
| CLIP | maximum | Same image-count band and source: gap, Arm C | −0.0516 | −0.0841 | −0.0207 |
| CLIP | maximum | Paired difference: same image-count band and source gap S-img − gap C | 0.0778 | 0.0525 | 0.1039 |
| CLIP | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.780 | 0.754 | 0.805 |
| CLIP | mean | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.722 | 0.687 | 0.758 |
| CLIP | mean | Same image-count band: gap, Arm A | 0.0580 | 0.0340 | 0.0811 |
| CLIP | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.765 | 0.738 | 0.790 |
| CLIP | mean | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.732 | 0.696 | 0.767 |
| CLIP | mean | Same image-count band: gap, Arm S | 0.0325 | 0.0088 | 0.0557 |
| CLIP | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.744 | 0.718 | 0.769 |
| CLIP | mean | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.732 | 0.698 | 0.766 |
| CLIP | mean | Same image-count band: gap, Arm S-img | 0.0114 | −0.0125 | 0.0349 |
| CLIP | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.580 | 0.547 | 0.613 |
| CLIP | mean | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.711 | 0.673 | 0.748 |
| CLIP | mean | Same image-count band: gap, Arm C | −0.1308 | −0.1588 | −0.1047 |
| CLIP | mean | Paired difference: same image-count band gap S-img − gap C | 0.1422 | 0.1213 | 0.1648 |
| CLIP | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.708 | 0.671 | 0.743 |
| CLIP | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.665 | 0.618 | 0.710 |
| CLIP | mean | Same image-count band and source: gap, Arm A | 0.0435 | 0.0112 | 0.0740 |
| CLIP | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.690 | 0.652 | 0.727 |
| CLIP | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.657 | 0.611 | 0.703 |
| CLIP | mean | Same image-count band and source: gap, Arm S | 0.0323 | 0.0009 | 0.0632 |
| CLIP | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.661 | 0.624 | 0.697 |
| CLIP | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.647 | 0.603 | 0.690 |
| CLIP | mean | Same image-count band and source: gap, Arm S-img | 0.0134 | −0.0184 | 0.0445 |
| CLIP | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.568 | 0.527 | 0.610 |
| CLIP | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.649 | 0.604 | 0.695 |
| CLIP | mean | Same image-count band and source: gap, Arm C | −0.0807 | −0.1131 | −0.0488 |
| CLIP | mean | Paired difference: same image-count band and source gap S-img − gap C | 0.0941 | 0.0670 | 0.1210 |
| ConvNeXt | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.782 | 0.757 | 0.804 |
| ConvNeXt | maximum | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.686 | 0.651 | 0.722 |
| ConvNeXt | maximum | Same image-count band: gap, Arm A | 0.0951 | 0.0704 | 0.1192 |
| ConvNeXt | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.774 | 0.749 | 0.797 |
| ConvNeXt | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.707 | 0.672 | 0.742 |
| ConvNeXt | maximum | Same image-count band: gap, Arm S | 0.0672 | 0.0435 | 0.0899 |
| ConvNeXt | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.748 | 0.725 | 0.771 |
| ConvNeXt | maximum | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.704 | 0.672 | 0.736 |
| ConvNeXt | maximum | Same image-count band: gap, Arm S-img | 0.0445 | 0.0227 | 0.0659 |
| ConvNeXt | maximum | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.658 | 0.629 | 0.688 |
| ConvNeXt | maximum | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.715 | 0.681 | 0.751 |
| ConvNeXt | maximum | Same image-count band: gap, Arm C | −0.0575 | −0.0825 | −0.0337 |
| ConvNeXt | maximum | Paired difference: same image-count band gap S-img − gap C | 0.1020 | 0.0847 | 0.1198 |
| ConvNeXt | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.716 | 0.680 | 0.751 |
| ConvNeXt | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.651 | 0.605 | 0.697 |
| ConvNeXt | maximum | Same image-count band and source: gap, Arm A | 0.0653 | 0.0320 | 0.0985 |
| ConvNeXt | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.711 | 0.676 | 0.745 |
| ConvNeXt | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.664 | 0.619 | 0.709 |
| ConvNeXt | maximum | Same image-count band and source: gap, Arm S | 0.0471 | 0.0159 | 0.0782 |
| ConvNeXt | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.686 | 0.652 | 0.718 |
| ConvNeXt | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.650 | 0.609 | 0.690 |
| ConvNeXt | maximum | Same image-count band and source: gap, Arm S-img | 0.0362 | 0.0062 | 0.0645 |
| ConvNeXt | maximum | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.628 | 0.590 | 0.668 |
| ConvNeXt | maximum | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.665 | 0.620 | 0.710 |
| ConvNeXt | maximum | Same image-count band and source: gap, Arm C | −0.0368 | −0.0679 | −0.0068 |
| ConvNeXt | maximum | Paired difference: same image-count band and source gap S-img − gap C | 0.0730 | 0.0507 | 0.0958 |
| ConvNeXt | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm A | 0.785 | 0.760 | 0.809 |
| ConvNeXt | mean | Same image-count band: AUROC positives vs retained negatives, Arm A | 0.725 | 0.690 | 0.760 |
| ConvNeXt | mean | Same image-count band: gap, Arm A | 0.0599 | 0.0368 | 0.0825 |
| ConvNeXt | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S | 0.775 | 0.749 | 0.800 |
| ConvNeXt | mean | Same image-count band: AUROC positives vs retained negatives, Arm S | 0.735 | 0.699 | 0.771 |
| ConvNeXt | mean | Same image-count band: gap, Arm S | 0.0399 | 0.0156 | 0.0633 |
| ConvNeXt | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm S-img | 0.747 | 0.720 | 0.771 |
| ConvNeXt | mean | Same image-count band: AUROC positives vs retained negatives, Arm S-img | 0.723 | 0.688 | 0.758 |
| ConvNeXt | mean | Same image-count band: gap, Arm S-img | 0.0234 | −0.0006 | 0.0468 |
| ConvNeXt | mean | Same image-count band: AUROC all patients, positives vs all negatives, Arm C | 0.626 | 0.594 | 0.658 |
| ConvNeXt | mean | Same image-count band: AUROC positives vs retained negatives, Arm C | 0.709 | 0.671 | 0.748 |
| ConvNeXt | mean | Same image-count band: gap, Arm C | −0.0834 | −0.1099 | −0.0582 |
| ConvNeXt | mean | Paired difference: same image-count band gap S-img − gap C | 0.1068 | 0.0890 | 0.1256 |
| ConvNeXt | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm A | 0.710 | 0.673 | 0.745 |
| ConvNeXt | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm A | 0.668 | 0.623 | 0.711 |
| ConvNeXt | mean | Same image-count band and source: gap, Arm A | 0.0421 | 0.0109 | 0.0719 |
| ConvNeXt | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S | 0.716 | 0.679 | 0.751 |
| ConvNeXt | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S | 0.679 | 0.632 | 0.723 |
| ConvNeXt | mean | Same image-count band and source: gap, Arm S | 0.0370 | 0.0054 | 0.0666 |
| ConvNeXt | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm S-img | 0.675 | 0.638 | 0.711 |
| ConvNeXt | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm S-img | 0.649 | 0.604 | 0.692 |
| ConvNeXt | mean | Same image-count band and source: gap, Arm S-img | 0.0268 | −0.0043 | 0.0567 |
| ConvNeXt | mean | Same image-count band and source: AUROC all patients, positives vs all negatives, Arm C | 0.604 | 0.563 | 0.646 |
| ConvNeXt | mean | Same image-count band and source: AUROC positives vs retained negatives, Arm C | 0.661 | 0.617 | 0.706 |
| ConvNeXt | mean | Same image-count band and source: gap, Arm C | −0.0568 | −0.0888 | −0.0258 |
| ConvNeXt | mean | Paired difference: same image-count band and source gap S-img − gap C | 0.0835 | 0.0595 | 0.1084 |


### Table S12.8b. ISIC 2020 replication: patients by image-count band and group

Patient counts by group and band of total images. Image count includes every image of the patient in the final cohort; counts are integers.

| Image-count band | Positive | Retained negative | Removed negative |
|---|---|---|---|
| 2-5 | 130 | 82 | 394 |
| 6-10 | 72 | 42 | 240 |
| 11-20 | 104 | 119 | 306 |
| 21-40 | 89 | 176 | 162 |
| 41+ | 28 | 57 | 39 |


### Table S12.8c. ISIC 2020 replication: patients by image-count band, source and group

Patient counts by image-count band, source (short names) and group; every count is an integer.

| Image-count band | Source | Positive | Retained negative | Removed negative |
|---|---|---|---|---|
| 2-5 | Hospital Clínic de Barcelona | 13 | 0 | 44 |
| 2-5 | Memorial Sloan Kettering | 43 | 15 | 9 |
| 2-5 | Sydney Melanoma Diagnostic Centre | 72 | 62 | 242 |
| 2-5 | University of Queensland Diamantina Institute | 1 | 2 | 9 |
| 2-5 | ViDIR/Medical University of Vienna | 1 | 3 | 90 |
| 6-10 | Hospital Clínic de Barcelona | 16 | 2 | 18 |
| 6-10 | Memorial Sloan Kettering | 27 | 22 | 14 |
| 6-10 | Sydney Melanoma Diagnostic Centre | 18 | 5 | 28 |
| 6-10 | University of Queensland Diamantina Institute | 0 | 5 | 44 |
| 6-10 | ViDIR/Medical University of Vienna | 11 | 8 | 136 |
| 11-20 | Hospital Clínic de Barcelona | 31 | 16 | 57 |
| 11-20 | Memorial Sloan Kettering | 43 | 71 | 34 |
| 11-20 | Sydney Melanoma Diagnostic Centre | 8 | 4 | 2 |
| 11-20 | University of Queensland Diamantina Institute | 2 | 11 | 84 |
| 11-20 | ViDIR/Medical University of Vienna | 20 | 17 | 129 |
| 21-40 | Hospital Clínic de Barcelona | 54 | 26 | 49 |
| 21-40 | Memorial Sloan Kettering | 30 | 115 | 41 |
| 21-40 | University of Queensland Diamantina Institute | 3 | 33 | 59 |
| 21-40 | ViDIR/Medical University of Vienna | 2 | 2 | 13 |
| 41+ | Hospital Clínic de Barcelona | 20 | 6 | 4 |
| 41+ | Memorial Sloan Kettering | 5 | 34 | 4 |
| 41+ | University of Queensland Diamantina Institute | 3 | 17 | 31 |


### Table S12.9a. ISIC 2020 replication: per-source gaps (added after the results were seen)

Within-source gaps restrict both positives and negatives to patients of one source; entries are means over the ten patient-level partitions (Arm S and Arm S-img: the mean across a partition's draws), with 95% confidence intervals shown in parentheses (low to high) and rounded half-up from full precision to three decimal places. Gap = AUROC on all patients minus AUROC on biopsied patients (those having at least one biopsied image). Arm A trained on everyone; Arm S sampled from everyone the same count of negative patients as C; Arm S-img equals S plus approximate matching on negative-patient images; Arm C trained only on biopsied images. Bootstrap draws giving a source zero positive or retained-negative patient weight are skipped and counted in Table S12.9b.

| Source | Encoder | Pooling | Arm A | Arm S | Arm S-img | Arm C | S-img minus C |
|---|---|---|---|---|---|---|---|
| Hospital Clínic de Barcelona | DINOv2 | maximum | 0.092 (0.031 to 0.157) | 0.075 (0.017 to 0.137) | 0.055 (−0.002 to 0.115) | 0.078 (0.013 to 0.144) | −0.023 (−0.053 to 0.007) |
| Hospital Clínic de Barcelona | DINOv2 | mean | −0.006 (−0.065 to 0.054) | −0.044 (−0.101 to 0.015) | −0.080 (−0.142 to −0.018) | −0.051 (−0.111 to 0.010) | −0.029 (−0.059 to 0.002) |
| Hospital Clínic de Barcelona | CLIP | maximum | 0.036 (−0.030 to 0.101) | 0.047 (−0.012 to 0.106) | 0.019 (−0.035 to 0.072) | 0.022 (−0.039 to 0.082) | −0.003 (−0.035 to 0.029) |
| Hospital Clínic de Barcelona | CLIP | mean | −0.048 (−0.111 to 0.014) | −0.055 (−0.111 to 0.002) | −0.136 (−0.196 to −0.078) | −0.133 (−0.192 to −0.075) | −0.003 (−0.036 to 0.029) |
| Hospital Clínic de Barcelona | ConvNeXt | maximum | 0.099 (0.034 to 0.167) | 0.086 (0.023 to 0.149) | 0.066 (0.009 to 0.122) | 0.063 (0.004 to 0.122) | 0.003 (−0.031 to 0.036) |
| Hospital Clínic de Barcelona | ConvNeXt | mean | −0.006 (−0.071 to 0.060) | −0.043 (−0.100 to 0.015) | −0.098 (−0.158 to −0.039) | −0.104 (−0.162 to −0.047) | 0.006 (−0.020 to 0.031) |
| Memorial Sloan Kettering | DINOv2 | maximum | 0.006 (−0.008 to 0.020) | 0.002 (−0.012 to 0.016) | 0.001 (−0.013 to 0.016) | −0.005 (−0.020 to 0.011) | 0.006 (−0.004 to 0.017) |
| Memorial Sloan Kettering | DINOv2 | mean | −0.002 (−0.014 to 0.010) | −0.005 (−0.017 to 0.007) | −0.006 (−0.018 to 0.007) | −0.007 (−0.019 to 0.004) | 0.002 (−0.005 to 0.008) |
| Memorial Sloan Kettering | CLIP | maximum | 0.003 (−0.012 to 0.018) | 0.005 (−0.010 to 0.020) | 0.004 (−0.011 to 0.018) | −0.004 (−0.019 to 0.010) | 0.008 (−0.003 to 0.020) |
| Memorial Sloan Kettering | CLIP | mean | −0.003 (−0.016 to 0.009) | −0.003 (−0.016 to 0.009) | −0.003 (−0.017 to 0.009) | −0.013 (−0.026 to 0.000) | 0.010 (0.001 to 0.018) |
| Memorial Sloan Kettering | ConvNeXt | maximum | 0.007 (−0.008 to 0.023) | 0.007 (−0.008 to 0.022) | 0.009 (−0.005 to 0.023) | −0.008 (−0.023 to 0.006) | 0.017 (0.008 to 0.028) |
| Memorial Sloan Kettering | ConvNeXt | mean | −0.004 (−0.018 to 0.009) | −0.004 (−0.017 to 0.009) | −0.006 (−0.019 to 0.007) | −0.011 (−0.025 to 0.001) | 0.006 (−0.001 to 0.013) |
| Sydney Melanoma Diagnostic Centre | DINOv2 | maximum | 0.147 (0.093 to 0.203) | 0.123 (0.070 to 0.177) | 0.119 (0.065 to 0.175) | −0.030 (−0.082 to 0.023) | 0.150 (0.100 to 0.202) |
| Sydney Melanoma Diagnostic Centre | DINOv2 | mean | 0.166 (0.107 to 0.228) | 0.118 (0.059 to 0.179) | 0.116 (0.057 to 0.178) | −0.076 (−0.129 to −0.025) | 0.192 (0.137 to 0.251) |
| Sydney Melanoma Diagnostic Centre | CLIP | maximum | 0.151 (0.093 to 0.211) | 0.115 (0.064 to 0.169) | 0.102 (0.051 to 0.154) | −0.023 (−0.076 to 0.028) | 0.125 (0.082 to 0.171) |
| Sydney Melanoma Diagnostic Centre | CLIP | mean | 0.133 (0.073 to 0.194) | 0.117 (0.061 to 0.176) | 0.100 (0.045 to 0.159) | −0.061 (−0.116 to −0.008) | 0.161 (0.109 to 0.216) |
| Sydney Melanoma Diagnostic Centre | ConvNeXt | maximum | 0.159 (0.105 to 0.217) | 0.124 (0.072 to 0.180) | 0.119 (0.072 to 0.170) | 0.004 (−0.047 to 0.054) | 0.115 (0.073 to 0.158) |
| Sydney Melanoma Diagnostic Centre | ConvNeXt | mean | 0.135 (0.085 to 0.190) | 0.123 (0.069 to 0.180) | 0.123 (0.070 to 0.179) | −0.033 (−0.087 to 0.016) | 0.156 (0.107 to 0.210) |
| University of Queensland Diamantina Institute | DINOv2 | maximum | 0.070 (0.013 to 0.128) | 0.079 (0.021 to 0.141) | 0.082 (0.021 to 0.147) | 0.104 (0.039 to 0.175) | −0.022 (−0.068 to 0.019) |
| University of Queensland Diamantina Institute | DINOv2 | mean | 0.053 (−0.001 to 0.113) | 0.060 (0.004 to 0.124) | 0.062 (0.007 to 0.126) | 0.061 (0.011 to 0.116) | 0.001 (−0.034 to 0.037) |
| University of Queensland Diamantina Institute | CLIP | maximum | 0.117 (0.045 to 0.196) | 0.114 (0.045 to 0.187) | 0.086 (0.027 to 0.148) | 0.072 (0.014 to 0.135) | 0.014 (−0.018 to 0.047) |
| University of Queensland Diamantina Institute | CLIP | mean | 0.052 (−0.006 to 0.116) | 0.056 (0.001 to 0.121) | 0.045 (−0.003 to 0.100) | 0.047 (−0.006 to 0.107) | −0.002 (−0.029 to 0.027) |
| University of Queensland Diamantina Institute | ConvNeXt | maximum | 0.101 (0.038 to 0.174) | 0.124 (0.059 to 0.200) | 0.101 (0.043 to 0.169) | 0.121 (0.056 to 0.198) | −0.020 (−0.058 to 0.013) |
| University of Queensland Diamantina Institute | ConvNeXt | mean | 0.037 (−0.014 to 0.096) | 0.070 (0.010 to 0.140) | 0.051 (0.005 to 0.104) | 0.067 (0.012 to 0.131) | −0.016 (−0.049 to 0.014) |
| ViDIR/Medical University of Vienna | DINOv2 | maximum | 0.074 (−0.009 to 0.168) | 0.061 (−0.021 to 0.149) | 0.069 (−0.021 to 0.166) | 0.038 (−0.052 to 0.133) | 0.031 (−0.015 to 0.078) |
| ViDIR/Medical University of Vienna | DINOv2 | mean | 0.012 (−0.058 to 0.090) | 0.002 (−0.071 to 0.083) | −0.008 (−0.088 to 0.078) | 0.004 (−0.074 to 0.088) | −0.011 (−0.057 to 0.033) |
| ViDIR/Medical University of Vienna | CLIP | maximum | 0.054 (−0.016 to 0.133) | 0.025 (−0.043 to 0.097) | 0.035 (−0.041 to 0.112) | 0.062 (−0.024 to 0.152) | −0.027 (−0.064 to 0.010) |
| ViDIR/Medical University of Vienna | CLIP | mean | 0.034 (−0.050 to 0.126) | 0.012 (−0.062 to 0.090) | −0.009 (−0.082 to 0.070) | −0.001 (−0.073 to 0.077) | −0.008 (−0.052 to 0.036) |
| ViDIR/Medical University of Vienna | ConvNeXt | maximum | 0.095 (0.011 to 0.190) | 0.108 (0.020 to 0.206) | 0.100 (0.012 to 0.195) | 0.103 (0.017 to 0.193) | −0.003 (−0.035 to 0.029) |
| ViDIR/Medical University of Vienna | ConvNeXt | mean | 0.055 (−0.022 to 0.140) | 0.062 (−0.018 to 0.148) | 0.049 (−0.025 to 0.128) | 0.063 (−0.019 to 0.150) | −0.014 (−0.062 to 0.034) |


### Table S12.9b. ISIC 2020 replication: per-source gaps (added after the results were seen): patients, same-source pair shares and skipped draws

Patient counts are broken down by group and source; retained negatives have at least one biopsied image, removed negatives have none. For a source within a cohort, pair share = its positive-negative patient pair count divided by the sum of those pair counts across the five sources. Three decimal places apply to shares. A skipped bootstrap draw gives zero weight to all positives and retained negatives in that source.

| Source | Positive | Retained negative | Removed negative | Share of same-source pairs, full cohort | Share of same-source pairs, biopsied cohort | Skipped bootstrap draws |
|---|---|---|---|---|---|---|
| Hospital Clínic de Barcelona | 134 | 50 | 172 | 0.224 | 0.126 | 0 |
| Memorial Sloan Kettering | 148 | 257 | 102 | 0.400 | 0.713 | 0 |
| Sydney Melanoma Diagnostic Centre | 98 | 71 | 272 | 0.253 | 0.130 | 0 |
| University of Queensland Diamantina Institute | 9 | 68 | 227 | 0.020 | 0.011 | 1 |
| ViDIR/Medical University of Vienna | 34 | 30 | 368 | 0.102 | 0.019 | 0 |


### Table S12.10. ISIC 2020 replication: penalties chosen

Stored shards hold 50 outer-fold fits for Arms A and C and 500 for Arms S and S-img. The mixed-penalty column counts partitions (out of 10) under Arms A and C, and partition-draw pairs (out of 100) under Arms S and S-img in which folds picked more than one penalty. No fit ever chose the smallest or largest penalty. Primary cell (DINOv2, maximum) gaps, three decimal places: Arm A 0.073 across 7 single-penalty partitions and 0.074 across 3 mixed-penalty partitions; Arm C −0.076 in 1 single-penalty partition and −0.062 in 9 mixed-penalty partitions.

| Encoder | Pooling | Arm | Fits | Fits at the smallest penalty | Fits at the largest penalty | Most frequent penalty | Partitions (or partition-draw pairs) in which folds chose more than one penalty |
|---|---|---|---|---|---|---|---|
| DINOv2 | maximum | Arm A | 50 | 0 | 0 | 0.01 | 3 |
| DINOv2 | maximum | Arm S | 500 | 0 | 0 | 0.1 | 81 |
| DINOv2 | maximum | Arm S-img | 500 | 0 | 0 | 0.1 | 22 |
| DINOv2 | maximum | Arm C | 50 | 0 | 0 | 1 | 9 |
| DINOv2 | mean | Arm A | 50 | 0 | 0 | 0.001 | 2 |
| DINOv2 | mean | Arm S | 500 | 0 | 0 | 0.1 | 73 |
| DINOv2 | mean | Arm S-img | 500 | 0 | 0 | 0.1 | 9 |
| DINOv2 | mean | Arm C | 50 | 0 | 0 | 1 | 10 |
| CLIP | maximum | Arm A | 50 | 0 | 0 | 0.01 | 1 |
| CLIP | maximum | Arm S | 500 | 0 | 0 | 0.1 | 82 |
| CLIP | maximum | Arm S-img | 500 | 0 | 0 | 0.1 | 78 |
| CLIP | maximum | Arm C | 50 | 0 | 0 | 1 | 8 |
| CLIP | mean | Arm A | 50 | 0 | 0 | 0.001 | 5 |
| CLIP | mean | Arm S | 500 | 0 | 0 | 0.1 | 52 |
| CLIP | mean | Arm S-img | 500 | 0 | 0 | 0.1 | 46 |
| CLIP | mean | Arm C | 50 | 0 | 0 | 1 | 7 |
| ConvNeXt | maximum | Arm A | 50 | 0 | 0 | 0.01 | 0 |
| ConvNeXt | maximum | Arm S | 500 | 0 | 0 | 0.1 | 28 |
| ConvNeXt | maximum | Arm S-img | 500 | 0 | 0 | 0.1 | 90 |
| ConvNeXt | maximum | Arm C | 50 | 0 | 0 | 1 | 9 |
| ConvNeXt | mean | Arm A | 50 | 0 | 0 | 0.001 | 6 |
| ConvNeXt | mean | Arm S | 500 | 0 | 0 | 0.1 | 6 |
| ConvNeXt | mean | Arm S-img | 500 | 0 | 0 | 0.1 | 91 |
| ConvNeXt | mean | Arm C | 50 | 0 | 0 | 1 | 6 |

---

## Supplementary figures

Vector PDFs and PNGs accompany the public release bundle under `figures/`.

**Figure S1. Patient flow and analysis arms (`figS1_patient_flow.pdf`).** The full PAD-UFES-20 cohort of 1,373 patients (643 positive, 730 negative; 2,298 images) divides into 783 biopsied patients (643 positive, 140 negative; 1,478 images of these patients, of which 1,342 were biopsied) and 590 not biopsied negative patients (820 images). The four boxes show the patients and images used by Arms A, A-restricted, B and C. The dashed box lists the post-protocol analyses: Arm C's models are also tested on all 1,373 patients, and Arm S (size-matched training control) is tested on all patients.

**Figure S2. Duplicate sensitivity analyses (`figS2_duplicate_analyses.pdf`).** Δ<sub>select</sub> point estimates for group-aware folds (left) and duplicate-collapsed data (right) at pHash Hamming thresholds 6, 8 and 10, for the three protocol encoders and both poolings, on a single patient-level partition. Filled markers: grouped inner folds (group-aware panel, thresholds 8 and 10; rerun with inner cross-validation folds grouped by duplicate component). Open markers: original values with inner folds not grouped (threshold 6 in the group-aware panel, and the whole duplicate-collapsed panel, which was not rerun). No confidence interval is defined for single-partition cells.

**Figure S3. Mechanism (Arm A scores) (`figS3_mechanism.pdf`).** All values use Arm A patient scores on PAD-UFES-20. Panel A: mean AUROC of positives against removed negatives (y axis) against mean AUROC of positives against retained negatives (x axis) over the 10 patient-level partitions, with min–max bars across partitions (minimum and maximum over partitions, not confidence intervals), for each encoder and pooling; open markers show the supplementary DINOv2-B/14 earlier pipeline. The identity Δ<sub>select</sub> = (590/730) × (difference between the two AUROCs) relates the axes (590 removed and 140 retained negatives, 643 positives). Panel B: mean removed-versus-retained AUROC contrast (positives vs removed negatives minus positives vs retained negatives) by negative diagnosis — Actinic keratosis (ACK), Melanocytic naevus (NEV) and Seborrhoeic keratosis (SEK) — for each encoder and pooling.

---

## Reporting checklists (Version 12)

Section and table numbers refer to the main paper, Version 12. Item numbers were taken from the published checklists. "NR" means the dataset paper does not report the item.

### TRIPOD+AI [C1]

| Item | Where | Item | Where |
|---|---|---|---|
| 1 Title | Title | 13 Class imbalance | 2.3 (no class weights) |
| 2 Abstract | Abstract | 14 Fairness | 4.4, Table S9 |
| 3a-b Context, purpose | 1 (audit; no intended clinical use) | 15 Model output | 2.3, 3.1, Tables S7 and S12.5b |
| 3c Health inequalities | 4.4 (skin type missing) | 16 Training vs evaluation data | 2.2, 2.6, Table 1 |
| 4 Objectives | 1 | 17 Ethics | Declarations |
| 5a-b Data, dates | 2.1, 2.6 (ISIC 2020 collection dates not reported) | 18a-b Funding, interests | Declarations |
| 6a-b Setting, eligibility | 2.1, 2.2, 2.6 | 18c-d Protocol, registration | 2.5, 2.6 (not registered) |
| 6c Treatments | Not applicable | 18e-f Data, code | Declarations |
| 7 Data preparation | 2.1, 2.3, 2.6 | 19 Patient involvement | None |
| 8a-b Outcome, assessors | 2.1, 2.2, 2.6 | 20a-b Flow, characteristics | Table 1, Figure S1, Table S3 (PAD-UFES-20 negative patients only; sex, age of patients with cancer, and ISIC 2020 age and sex not reported) |
| 8c Blinding | NR | 20c Comparison with development data | Internal cross-validation only; characteristics not tabulated by fold |
| 9a-c Predictors | 2.3 (image features) | 21 Numbers per analysis | Tables 1 to 4 |
| 10 Sample size | Fixed available dataset; no calculation | 22 Model specification | 2.3, Table S5 (no model released) |
| 11 Missing data | 2.1, 2.6, 4.4 | 23a-b Performance, heterogeneity | 3.1 to 3.3 |
| 12a-c Analysis, model building | 2.3, 2.4, 2.6 | 24 Updating | Not applicable |
| 12d-e Heterogeneity, measures | 2.4, 2.6 | 25, 26 Interpretation, limitations | 4.1 to 4.4 |
| 12f-g Updating, predictions | Not applicable; 2.3 | 27a-c Usability, next steps | No clinical use proposed; 4.3 |

### STARD 2015 [C2], items on participants and the reference standard

| Item | Where |
|---|---|
| 6 to 8 Eligibility, identification, setting and dates | 2.1, 2.2, 2.6 |
| 9 Consecutive, random or convenience series | NR |
| 10b, 11 Reference standard and rationale | 2.1, 2.6 |
| 12a Test cut-offs | 2.4, 3.1, Tables S7.3 and S12.5b |
| 13b Information available to assessors | Dermatologists examined the lesion; otherwise NR |
| 15 Indeterminate results | 2.1 (inconclusive biopsies removed by the source; number NR); 2.6 (three images) |
| 16 Missing data | 2.1, 2.6, 4.4 |
| 19, 20 Flow, characteristics | Figure S1, Table 1, Table S3 (PAD-UFES-20 negative patients only; sex, age of patients with cancer, and ISIC 2020 age and sex not reported) |
| 21b Alternative diagnoses | Tables S2 and S3.11 (PAD-UFES-20); not tabulated for ISIC 2020 |
| 22 Interval between test and reference standard | NR |
| 24 Accuracy with precision | Tables 2 to 4 |

### CLAIM 2024 [C3]

| Items | Where |
|---|---|
| 1 to 4 Title, abstract, background, aims | Title, Abstract, 1 |
| 5, 6 Retrospective design, goal | 2.1, 2.6, 1 |
| 7, 8, 10 Sources, criteria, subsets | 2.1, 2.2, 2.6 |
| 9, 12 Preprocessing, missing data | 2.3, Table S5; 2.1, 2.6 |
| 11 De-identification | Declarations |
| 13 Image acquisition | 1 (smartphones); Table S3.10 (no device field); 2.6 (dermoscopy) |
| 14 to 16 Reference standard and source | 2.1, 2.6 |
| 17, 18 Test-set annotation, rater variability | As item 14; variability NR |
| 19 to 21 Partitions, level, sample size | 2.3, 2.4; patient level; fixed dataset |
| 22 to 26 Model, software, initialisation, training, selection | 2.3, Table S5 (feature-extraction software; analysis software in the released code) |
| 27 Ensembling | None |
| 28 to 30 Metrics, uncertainty, robustness | 2.4 to 2.6 |
| 31 Explainability | Not done |
| 32, 33 Internal and external testing | Internal only, in each of two datasets (4.4) |
| 34 Trial registration | Not applicable |
| 35 to 38 Numbers, characteristics, performance | Tables 1 to 4 (characteristics for the whole cohort, not by fold) |
| 39 Failure analysis | Individual errors not analysed; ranking by negative diagnosis in Table S2 |
| 40, 41 Limitations, implications | 4.3, 4.4 |
| 42 to 44 Protocol, availability, funding | 2.5, 2.6, Declarations |

**Checklist sources.**
- C1: Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378
- C2: Bossuyt PM, Reitsma JB, Bruns DE, Gatsonis CA, Glasziou PP, Irwig L, et al. STARD 2015: an updated list of essential items for reporting diagnostic accuracy studies. BMJ. 2015;351:h5527. doi:10.1136/bmj.h5527
- C3: Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6(4):e240300. doi:10.1148/ryai.240300
