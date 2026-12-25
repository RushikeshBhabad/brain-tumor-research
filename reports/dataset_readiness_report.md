# Top-7 Open Datasets Readiness Report

Generated: `2026-12-25T07:51:37.628354+00:00`

## Summary Table

| Dataset ID | Category | Home-Accessible | Status | Rows | Unique Subjects | Final Features | Class Balance (Overall) | CV Strategy | Calibration |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `01_qwn_nir_brain_tumour` | `true_brain_tumour` | No (Lab) | `ready` | 739 | 738 | 168 | 0: 209, 1: 530 | `StratifiedGroupKFold(n_splits=5)` | `sigmoid` |
| `02_glioma_cognitive` | `true_brain_tumour` | Yes | `ready` | 46 | 46 | 28 | 0: 29, 1: 17 | `StratifiedGroupKFold(n_splits=5)` | `sigmoid` |
| `03_newhandpd_drawing` | `neuro_proxy` | Yes | `ready` | 594 | 66 | 95 | 0: 315, 1: 279 | `StratifiedGroupKFold(n_splits=5)` | `sigmoid` |
| `04_daphnet_gait_imu` | `neuro_proxy` | Yes | `ready` | 17789 | 10 | 168 | 0: 16065, 1: 1724 | `StratifiedGroupKFold(n_splits=5)` | `isotonic` |
| `05_uci_voice_acoustics` | `neuro_proxy` | Yes | `ready` | 195 | 32 | 28 | 0: 48, 1: 147 | `StratifiedGroupKFold(n_splits=5)` | `sigmoid` |
| `06_uci_glioma_grading_759` | `true_brain_tumour_lab` | No (Lab) | `ready` | 858 | 858 | 31 | 0: 498, 1: 360 | `StratifiedGroupKFold(n_splits=5)` | `sigmoid` |
| `07_cgga_glioma_cohort` | `true_brain_tumour_lab` | No (Lab) | `ready` | 1013 | 1013 | 209 | 0: 625, 1: 388 | `StratifiedGroupKFold(n_splits=5)_on_mRNAseq_693_external_test_mRNAseq_325_fold_-1` | `sigmoid` |

## Per-Dataset Details & Recommended Starter Models

### `01_qwn_nir_brain_tumour` — QWN/NIR MPLB Brain Tumour Plasma
- **Primary Target:** `target_has_tumour` ({'0': 'non_tumour', '1': 'intracranial_tumour'})
- **Source Condition:** `brain_tumour_vs_non_tumour` | **Modality:** `plasma_nanosensor_spectroscopy_lab`
- **Has Healthy Controls:** `True`
- **Rows / Unique Subjects:** `739` rows across `738` unique `subject_id`s
- **Feature Counts:** `168` raw input -> `168` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 517 rows, 516 subjects, classes `{'0': 147, '1': 370}`
  - `val`: 111 rows, 111 subjects, classes `{'0': 31, '1': 80}`
  - `test`: 111 rows, 111 subjects, classes `{'0': 31, '1': 80}`
- **Train Balanced Class Weights:** `{'0': 1.758503, '1': 0.698649}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `CatBoostClassifier`, `LightGBM`, `LogisticRegression (L2, RobustScaled)`, `SVC (RBF, calibrated)`
- **Extra Feature Subsets:** `raw_126_sensor_features` (126 cols)
- **Scientific Safeguard Note:** Confirmed intracranial tumour plasma nanosensor benchmark (laboratory, not home-collected).

### `02_glioma_cognitive` — Glioma Cognitive Performance (CNS Vital Signs)
- **Primary Target:** `target_tumour_grade` ({'0': 'LGG', '1': 'HGG'})
- **Source Condition:** `glioma_hgg_vs_lgg` | **Modality:** `cognitive_assessment_home_adaptable`
- **Has Healthy Controls:** `False`
- **Rows / Unique Subjects:** `46` rows across `46` unique `subject_id`s
- **Feature Counts:** `28` raw input -> `28` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 32 rows, 32 subjects, classes `{'0': 21, '1': 11}`
  - `val`: 7 rows, 7 subjects, classes `{'0': 4, '1': 3}`
  - `test`: 7 rows, 7 subjects, classes `{'0': 4, '1': 3}`
- **Train Balanced Class Weights:** `{'0': 0.761905, '1': 1.454545}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `LogisticRegression (L2, C tuned)`, `SVC (RBF, calibrated)`, `RandomForestClassifier (shallow, regularized)`, `CatBoostClassifier (depth=3-4)`
- **Extra Feature Subsets:** `cognitive_only_subset` (22 cols)

### `03_newhandpd_drawing` — NewHandPD Spiral/Meander/Circle Drawings
- **Primary Target:** `target_neuro_abnormality` ({'0': 'healthy_control', '1': 'parkinsons'})
- **Source Condition:** `parkinsons_vs_control` | **Modality:** `drawing_image_and_kinematics_home_accessible`
- **Has Healthy Controls:** `True`
- **Rows / Unique Subjects:** `594` rows across `66` unique `subject_id`s
- **Feature Counts:** `99` raw input -> `95` final (dropped collinear: `4`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 414 rows, 46 subjects, classes `{'0': 225, '1': 189}`
  - `val`: 90 rows, 10 subjects, classes `{'0': 45, '1': 45}`
  - `test`: 90 rows, 10 subjects, classes `{'0': 45, '1': 45}`
- **Train Balanced Class Weights:** `{'0': 0.92, '1': 1.095238}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `SVC (RBF, RobustScaled, calibrated)`, `RandomForestClassifier`, `LightGBM`, `MLPClassifier (regularized, RobustScaled)`
- **Extra Feature Subsets:** `static_image_only_features` (48 cols), `dynamic_kinematic_features` (47 cols)
- **Scientific Safeguard Note:** Parkinson's drawing benchmark from official UNESP NewHandPD mirror (not brain tumour labels).

### `04_daphnet_gait_imu` — Daphnet Freezing of Gait (UCI #245)
- **Primary Target:** `target_neuro_abnormality` ({'0': 'normal_walking', '1': 'freezing_of_gait'})
- **Source Condition:** `parkinsons_gait_anomaly` | **Modality:** `triaxial_accelerometer_pocket_home_accessible`
- **Has Healthy Controls:** `True`
- **Rows / Unique Subjects:** `17789` rows across `10` unique `subject_id`s
- **Feature Counts:** `168` raw input -> `168` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 12105 rows, 6 subjects, classes `{'0': 10945, '1': 1160}`
  - `val`: 3310 rows, 2 subjects, classes `{'0': 3030, '1': 280}`
  - `test`: 2374 rows, 2 subjects, classes `{'0': 2090, '1': 284}`
- **Train Balanced Class Weights:** `{'0': 0.552992, '1': 5.217672}`
- **Calibration & Goal:** `isotonic` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `LightGBM`, `XGBoost / HistGradientBoostingClassifier`, `CatBoostClassifier`, `RandomForestClassifier`
- **Extra Feature Subsets:** `smartphone_pocket_subset` (112 cols)
- **Scientific Safeguard Note:** Parkinson's gait anomaly benchmark (not brain tumour labels).

### `05_uci_voice_acoustics` — Oxford Parkinson's Disease Voice Detection (UCI #174)
- **Primary Target:** `target_neuro_abnormality` ({'0': 'healthy_control', '1': 'parkinsons'})
- **Source Condition:** `parkinsons_vs_control` | **Modality:** `sustained_vowel_microphone_home_accessible`
- **Has Healthy Controls:** `True`
- **Rows / Unique Subjects:** `195` rows across `32` unique `subject_id`s
- **Feature Counts:** `28` raw input -> `28` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 135 rows, 22 subjects, classes `{'0': 36, '1': 99}`
  - `val`: 30 rows, 5 subjects, classes `{'0': 6, '1': 24}`
  - `test`: 30 rows, 5 subjects, classes `{'0': 6, '1': 24}`
- **Train Balanced Class Weights:** `{'0': 1.875, '1': 0.681818}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `SVC (RBF, RobustScaled, calibrated)`, `LogisticRegression (L2, RobustScaled)`, `RandomForestClassifier`, `CatBoostClassifier`
- **Extra Feature Subsets:** `home_mic_robust_features` (6 cols)
- **Scientific Safeguard Note:** Parkinson's sustained-vowel voice benchmark (not brain tumour labels).

### `06_uci_glioma_grading_759` — UCI Glioma Grading Clinical & Mutation Features (UCI #759)
- **Primary Target:** `target_tumour_grade` ({'0': 'LGG', '1': 'GBM'})
- **Source Condition:** `glioma_gbm_vs_lgg` | **Modality:** `clinical_and_somatic_mutation_panel_lab`
- **Has Healthy Controls:** `False`
- **Rows / Unique Subjects:** `858` rows across `858` unique `subject_id`s
- **Feature Counts:** `28` raw input -> `31` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `0`, missing indicators: `0`)
- **Split Breakdown (`stratified_group_split_search_70_15_15`):**
  - `train`: 600 rows, 600 subjects, classes `{'0': 348, '1': 252}`
  - `val`: 129 rows, 129 subjects, classes `{'0': 75, '1': 54}`
  - `test`: 129 rows, 129 subjects, classes `{'0': 75, '1': 54}`
- **Train Balanced Class Weights:** `{'0': 0.862069, '1': 1.190476}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `CatBoostClassifier`, `LightGBM`, `LogisticRegression (L2, RobustScaled)`, `RandomForestClassifier`
- **Extra Feature Subsets:** `mutations_only_20_genes` (20 cols), `clinical_plus_engineered` (11 cols)
- **Scientific Safeguard Note:** Non-imaging TCGA glioma clinical + somatic mutation panel (laboratory benchmark, not home-collected).

### `07_cgga_glioma_cohort` — CGGA Glioma mRNA-seq Cohort (mRNAseq_693 + mRNAseq_325)
- **Primary Target:** `target_tumour_grade_high` ({'0': 'WHO_II_or_III_lower_grade', '1': 'WHO_IV_GBM'})
- **Source Condition:** `glioma_who_grade` | **Modality:** `rna_seq_expression_and_clinical_lab`
- **Has Healthy Controls:** `False`
- **Rows / Unique Subjects:** `1013` rows across `1013` unique `subject_id`s
- **Feature Counts:** `207` raw input -> `209` final (dropped collinear: `0`, dropped >40% missing: `0`, dropped zero-var: `1`, missing indicators: `3`)
- **Split Breakdown (`strict_cohort_split_693_train_val_80_20_external_325_test`):**
  - `train`: 553 rows, 553 subjects, classes `{'0': 354, '1': 199}`
  - `val`: 139 rows, 139 subjects, classes `{'0': 89, '1': 50}`
  - `test`: 321 rows, 321 subjects, classes `{'0': 182, '1': 139}`
- **Train Balanced Class Weights:** `{'0': 0.781073, '1': 1.389447}`
- **Calibration & Goal:** `sigmoid` | Target accuracy benchmark: `86%` (`accuracy, balanced_accuracy, roc_auc, brier_score`)
- **Recommended Starter Models:** `LogisticRegression (L2, RobustScaled)`, `SVC (RBF, RobustScaled, calibrated)`, `LightGBM`, `CatBoostClassifier`
- **Extra Feature Subsets:** `preop_clinical_only` (3 cols), `clinical_plus_molecular_subset` (6 cols), `expression_only_200_genes_subset` (200 cols), `preop_plus_expression_200_subset` (203 cols)
- **Scientific Safeguard Note:** Non-imaging Chinese glioma RNA-seq + clinical cohort (laboratory benchmark, not home-collected).

## Scientific Safeguard Reminder

- Only **`01_qwn_nir_brain_tumour`**, **`02_glioma_cognitive`**, **`06_uci_glioma_grading_759`**, and **`07_cgga_glioma_cohort`** contain true confirmed brain tumour labels.
- **`03_newhandpd_drawing`**, **`04_daphnet_gait_imu`**, and **`05_uci_voice_acoustics`** are Parkinson's neurological proxy benchmarks (`target_neuro_abnormality`). They validate the home-sensor ML pipeline — **not** brain tumour detection.
- **External-cohort evaluation notes:** evaluate `01_qwn_nir_brain_tumour` separately on its 49-row `external_samples` (`metadata.csv: site_id == 'external_validation'`), and note that `07_cgga_glioma_cohort`'s `test` split is the entire independent `mRNAseq_325` cohort (`fold_id == -1`).
- Always evaluate using patient-grouped **`fold_id`** (`StratifiedGroupKFold`) and report **Balanced Accuracy**, **ROC-AUC**, and **Brier Score** alongside raw Accuracy.
