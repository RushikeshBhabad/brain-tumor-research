# Brain Tumour & Home-Sensor Neurological Classification Pipeline (Top-7 Open Datasets)

Reproducible, leakage-free Python pipeline that downloads **7 publicly open, non-imaging classification datasets**, transforms every raw archive into standardized ML-ready CSVs (`*_raw_clean.csv` for tree ensembles and `*_scaled.csv` for linear/kernel/neural models), saves train-fitted `preprocessor.joblib` pipelines, and verifies every cohort with automated `pytest` checks.

## Dataset Inventory

> **Scientific Safeguard:** Only Datasets **01, 02, 06, and 07** contain genuine confirmed brain tumour labels. Datasets **03, 04, and 05** come from Parkinson's cohorts (`target_neuro_abnormality`, `source_condition = "parkinsons_vs_control"` / `"parkinsons_gait_anomaly"`) and validate the **home-sensor ML pipeline** — *not* brain tumour detection.

| ID | Dataset | Category | Home-Accessible | Rows | Subjects | Final Features | Primary Target & Balance | Notes |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- |
| `01_qwn_nir_brain_tumour` | QWN/NIR MPLB Brain Tumour Plasma (Zenodo `23364299`) | `true_brain_tumour` | No (Lab) | 739 | 738 | 168 | `target_has_tumour` (`0`: 209, `1`: 530) | 690 NYU + 49 external plasma samples; replicate ID `CRES-000059` grouped; `target_tumour_type` (5 classes) |
| `02_glioma_cognitive` | Glioma Cognitive Performance (Figshare `9178007`) | `true_brain_tumour` | Yes | 46 | 46 | 28 | `target_tumour_grade` (`0` LGG: 29, `1` HGG: 17) | 7 CNS Vital Signs domains + composites; no MRI features; no healthy controls |
| `03_newhandpd_drawing` | NewHandPD Spiral/Meander/Circle (Official UNESP Mirror) | `neuro_proxy` | Yes | 594 | 66 | 95 | `target_neuro_abnormality` (`0` HC: 315, `1` PD: 279) | Static image + 660 matched 1000 Hz BiSP smart-pen signal files (`H_` vs `PD_` subject prefixing) |
| `04_daphnet_gait_imu` | Daphnet Freezing of Gait (`UCI #245`) | `neuro_proxy` | Yes | 17,789 | 10 | 168 | `target_neuro_abnormality` (`0` walk: 16,065, `1` freeze: 1,724) | Vectorized 2s FFT/Freeze-Index windows; `smartphone_pocket_subset` (112 cols); watch 90.3% class-0 imbalance |
| `05_uci_voice_acoustics` | Oxford Parkinson's Voice Detection (`UCI #174`) | `neuro_proxy` | Yes | 195 | 32 | 28 | `target_neuro_abnormality` (`0` HC: 48, `1` PD: 147) | Acoustic + pitch/complexity ratios; `home_mic_robust_features` (6 cols); dropped exact collinear duplicates |
| `06_uci_glioma_grading_759` | TCGA Glioma Clinical & Mutation Features (`UCI #759`) | `true_brain_tumour_lab` | No (Lab) | 858 | 858 | 31 | `target_tumour_grade` (`0` LGG: 498, `1` GBM: 360) | Real `Case_ID`, train-only `race` OHE, 20 mutations + engineered panels; `target_tumour_type` (6 classes) |
| `07_cgga_glioma_cohort` | CGGA Glioma mRNA-seq (`mRNAseq_693` + `mRNAseq_325`) | `true_brain_tumour_lab` | No (Lab) | 1,013 | 1,013 | 209 | `target_tumour_grade_high` (`0` II/III: 625, `1` IV: 388) | Strict external cohort split (`693` train/val, `325` held-out `test`, `fold_id=-1`); train-only top-200 ANOVA gene selection |

### Data-Source Notes
- **`01_qwn_nir_brain_tumour`:** Uses Zenodo record `23364299` (concept `17343532`), parsing compact `.numbers` tables (`all_sensors_for_ML_deltas_median_combined.numbers` + `external_samples.numbers`) via `numbers-parser`. Sidecar `metadata.csv` preserves `site_id` (`NYU_internal` vs. `external_validation`) outside features for cross-site testing.
- **`03_newhandpd_drawing`:** Fetched from the official UNESP NewHandPD mirror zips (avoiding the unrelated 7.6 GB GitHub mirror).
- **`07_cgga_glioma_cohort`:** Official `www.cgga.org.cn` returned `HTTP 503 — Under Maintenance` at download time, so unmodified official CGGA `20200506` archives were fetched from the open HuggingFace mirror `mj0jpgg/tcga_cptac_cgga` (logged with SHA-256 hashes in [`reports/download_audit.json`](reports/download_audit.json)).

## Quick Reproduction

Large raw downloads, processed CSVs, and `.joblib` artifacts are excluded via `.gitignore`. Regenerate everything locally in ~60 seconds:

```bash
pip install -r requirements.txt
python3 src/run_all.py
pytest -v
```

Latest automated verification: **29 passed in 3.92s** (audit SHA-256 hashes & HTTP 200 status, zero NaN/inf across all splits, zero `subject_id` overlap across `train`/`val`/`test` and `fold_id`, proxy label integrity, zero leakage columns in lab tumour datasets `06` & `07`, CGGA clinical/molecular/gene subset integrity, single-row `preprocessor.joblib` inference parity, and readiness report completeness).

## Repository Layout

```text
├── config/datasets.yaml                       # Single source of truth for all 7 datasets
├── src/
│   ├── download.py                            # Streaming download + SHA-256 + audit logging
│   ├── preprocess_common.py                   # Leakage-free splitting, imputation, winsorizing, scaling
│   ├── prep_01_qwn_nir.py                     # QWN/NIR plasma nanosensors (.numbers)
│   ├── prep_02_glioma_cog.py                  # Figshare glioma cognitive domains (.mat)
│   ├── prep_03_newhandpd.py                   # UNESP NewHandPD images + smart-pen signals
│   ├── prep_04_daphnet.py                     # Vectorized Daphnet 2s FFT / Freeze-Index windows
│   ├── prep_05_uci_voice.py                   # UCI #174 voice acoustics + nonlinear ratios
│   ├── prep_06_uci_glioma.py                  # UCI #759 TCGA clinical + mutation panel
│   ├── prep_07_cgga_glioma.py                 # CGGA mRNAseq_693 + external mRNAseq_325 cohort
│   └── run_all.py                             # End-to-end orchestrator + report generator
├── tests/test_pipeline.py                     # 29 automated leakage & schema tests
├── data/processed/*/schema_and_stats.json     # Compact tracked schemas, class weights & feature subsets
├── reports/
│   ├── download_audit.json                    # Exact URLs, HTTP statuses & SHA-256 hashes
│   └── dataset_readiness_report.md            # Human-readable readiness table & starter models
└── requirements.txt
```

## Leakage-Free Preprocessing Contract

Every dataset folder under `data/processed/<dataset_id>/` exports:
- `full_clean.csv` — sanitized rows with patient-grouped `fold_id` (`StratifiedGroupKFold(n_splits=5)`; external CGGA `mRNAseq_325` marked `fold_id = -1`).
- `train_raw_clean.csv`, `val_raw_clean.csv`, `test_raw_clean.csv` — imputed, winsorized (`[1st, 99th]` train percentiles), collinearity-pruned (`|r| >= 0.999` on train) for tree models.
- `train_scaled.csv`, `val_scaled.csv`, `test_scaled.csv` — `RobustScaler` fit on train only for linear/SVM/MLP models.
- `preprocessor.joblib` — end-to-end sklearn inference `Pipeline`.
- `schema_and_stats.json` — targets, label maps, balanced train class weights, recommended calibration (`sigmoid` or `isotonic`), and ablation feature subsets.

Always report **Balanced Accuracy**, **ROC-AUC**, **Macro-F1**, and **Brier Score** alongside raw Accuracy (especially on imbalanced `04_daphnet_gait_imu`, and evaluate `01_qwn_nir_brain_tumour`'s 49-row external split and `07_cgga_glioma_cohort`'s 321-row `mRNAseq_325` test split separately).
