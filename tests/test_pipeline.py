"""Automated verification tests for the Top-7 Open Datasets Pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

ALL_DATASETS = [
    "01_qwn_nir_brain_tumour",
    "02_glioma_cognitive",
    "03_newhandpd_drawing",
    "04_daphnet_gait_imu",
    "05_uci_voice_acoustics",
    "06_uci_glioma_grading_759",
    "07_cgga_glioma_cohort",
]

PROXY_DATASETS = [
    "03_newhandpd_drawing",
    "04_daphnet_gait_imu",
    "05_uci_voice_acoustics",
]

LAB_TUMOUR_NO_LEAK = [
    "06_uci_glioma_grading_759",
    "07_cgga_glioma_cohort",
]

FORBIDDEN_LEAK_COLS = {
    "project",
    "primary_diagnosis",
    "histology",
    "os",
    "censor",
    "censor_alive_0_dead_1",
    "chemo_status",
    "chemo_status_tmz_treated_1_un_treated_0",
    "radio_status",
    "radio_status_treated_1_un_treated_0",
}

SPLIT_FILES = [
    "train_raw_clean.csv",
    "val_raw_clean.csv",
    "test_raw_clean.csv",
    "train_scaled.csv",
    "val_scaled.csv",
    "test_scaled.csv",
]


def _load_schema(ds_id: str) -> dict:
    p = PROCESSED_DIR / ds_id / "schema_and_stats.json"
    assert p.exists(), f"Missing schema_and_stats.json for {ds_id}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_download_audit_hashes_and_status() -> None:
    audit_path = REPORTS_DIR / "download_audit.json"
    assert audit_path.exists(), "reports/download_audit.json is missing"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for ds_id in ALL_DATASETS:
        assert ds_id in audit["datasets"], f"{ds_id} missing from download_audit.json"
        ds_entry = audit["datasets"][ds_id]
        assert ds_entry["status"] == "ready", f"{ds_id} status={ds_entry['status']}"
        files = ds_entry.get("files", [])
        assert len(files) >= 1, f"{ds_id} logged zero downloaded files"
        for fobj in files:
            assert fobj["http_status"] == 200, f"Bad HTTP status for {fobj}"
            assert isinstance(fobj["sha256"], str) and len(fobj["sha256"]) == 64, (
                f"Invalid SHA-256 hash for {fobj}"
            )
            assert fobj["size_bytes"] > 0, f"Empty file logged: {fobj}"


@pytest.mark.parametrize("ds_id", ALL_DATASETS)
def test_csv_load_schema_and_no_nan_inf(ds_id: str) -> None:
    schema = _load_schema(ds_id)
    feat_cols = schema["feature_columns_final"]
    ds_dir = PROCESSED_DIR / ds_id

    ref_cols = None
    for fname in SPLIT_FILES:
        df = pd.read_csv(ds_dir / fname)
        assert len(df) > 0, f"{ds_id}/{fname} is empty"
        if ref_cols is None:
            ref_cols = list(df.columns)
        else:
            assert list(df.columns) == ref_cols, f"Schema mismatch in {ds_id}/{fname}"

        X = df[feat_cols].to_numpy(dtype=np.float64)
        assert np.isfinite(X).all(), f"NaN or inf detected in {ds_id}/{fname} feature columns"


@pytest.mark.parametrize("ds_id", ALL_DATASETS)
def test_zero_patient_overlap_splits_and_cv_folds(ds_id: str) -> None:
    ds_dir = PROCESSED_DIR / ds_id
    tr = pd.read_csv(ds_dir / "train_raw_clean.csv")
    va = pd.read_csv(ds_dir / "val_raw_clean.csv")
    te = pd.read_csv(ds_dir / "test_raw_clean.csv")

    tr_s = set(tr["subject_id"].astype(str))
    va_s = set(va["subject_id"].astype(str))
    te_s = set(te["subject_id"].astype(str))

    assert tr_s.isdisjoint(va_s), f"{ds_id}: train/val subject overlap: {tr_s & va_s}"
    assert tr_s.isdisjoint(te_s), f"{ds_id}: train/test subject overlap: {tr_s & te_s}"
    assert va_s.isdisjoint(te_s), f"{ds_id}: val/test subject overlap: {va_s & te_s}"

    schema = _load_schema(ds_id)
    target = schema["primary_target"]
    all_classes = set(pd.concat([tr[target], va[target], te[target]]).unique())
    for split_name, sdf in (("train", tr), ("val", va), ("test", te)):
        assert set(sdf[target].unique()) == all_classes, (
            f"{ds_id}/{split_name} missing classes: {all_classes - set(sdf[target].unique())}"
        )

    full_df = pd.read_csv(ds_dir / "full_clean.csv")
    assert "fold_id" in full_df.columns
    folds_per_subject = full_df.groupby(full_df["subject_id"].astype(str))["fold_id"].nunique()
    assert (folds_per_subject == 1).all(), f"{ds_id}: subject appears in multiple CV folds!"


@pytest.mark.parametrize("ds_id", PROXY_DATASETS)
def test_proxy_label_integrity(ds_id: str) -> None:
    ds_dir = PROCESSED_DIR / ds_id
    for fname in ["full_clean.csv"] + SPLIT_FILES:
        cols = set(pd.read_csv(ds_dir / fname, nrows=0).columns)
        assert "target_has_tumour" not in cols, f"Forbidden label in {ds_id}/{fname}"
        assert "target_tumour_type" not in cols, f"Forbidden label in {ds_id}/{fname}"
        assert "target_neuro_abnormality" in cols, f"Missing target_neuro_abnormality in {ds_id}/{fname}"


@pytest.mark.parametrize("ds_id", LAB_TUMOUR_NO_LEAK)
def test_no_leakage_columns_in_lab_tumour_features(ds_id: str) -> None:
    schema = _load_schema(ds_id)
    feat_lower = {c.lower() for c in schema["feature_columns_final"]}
    raw_lower = {c.lower() for c in schema["feature_columns_raw_input"]}
    leaked_final = feat_lower & FORBIDDEN_LEAK_COLS
    leaked_raw = raw_lower & FORBIDDEN_LEAK_COLS
    assert not leaked_final, f"{ds_id}: leakage columns in final features: {leaked_final}"
    assert not leaked_raw, f"{ds_id}: leakage columns in raw input features: {leaked_raw}"


@pytest.mark.parametrize("ds_id", ALL_DATASETS)
def test_preprocessor_reloads_and_transforms_single_row(ds_id: str) -> None:
    schema = _load_schema(ds_id)
    ds_dir = PROCESSED_DIR / ds_id
    pipe = joblib.load(ds_dir / "preprocessor.joblib")

    full_df = pd.read_csv(ds_dir / "full_clean.csv")
    test_ids = set(pd.read_csv(ds_dir / "test_raw_clean.csv")["record_id"].astype(str))
    unseen_rows = full_df[full_df["record_id"].astype(str).isin(test_ids)]
    assert len(unseen_rows) >= 1

    raw_cols = schema["feature_columns_raw_input"]
    final_cols = schema["feature_columns_final"]
    single_row = unseen_rows.iloc[[0]][raw_cols]

    transformed = pipe.transform(single_row)
    assert transformed.shape == (1, len(final_cols))
    arr = transformed.to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all(), f"preprocessor produced NaN/inf on single test row for {ds_id}"

    rec_id = str(unseen_rows.iloc[0]["record_id"])
    test_scaled = pd.read_csv(ds_dir / "test_scaled.csv")
    expected = test_scaled[test_scaled["record_id"].astype(str) == rec_id][final_cols].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(arr, expected, rtol=1e-5, atol=1e-6)


def test_cgga_clinical_and_gene_subsets_populated() -> None:
    schema = _load_schema("07_cgga_glioma_cohort")
    subsets = schema["extra_feature_subsets"]
    assert len(subsets["preop_clinical_only"]) >= 3, f"Empty preop_clinical_only: {subsets}"
    assert len(subsets["clinical_plus_molecular_subset"]) >= 6, f"Missing molecular cols: {subsets}"
    assert len(subsets["expression_only_200_genes_subset"]) == 200
    assert "age" in schema["feature_columns_final"]
    assert "idh_mutation_status" in schema["feature_columns_final"]


def test_readiness_report_contains_all_datasets() -> None:
    report_path = REPORTS_DIR / "dataset_readiness_report.md"
    assert report_path.exists(), "reports/dataset_readiness_report.md is missing"
    text = report_path.read_text(encoding="utf-8")
    for ds_id in ALL_DATASETS:
        assert ds_id in text, f"{ds_id} missing from dataset_readiness_report.md"
    for keyword in ("Rows", "Unique Subjects", "Final Features", "Recommended Starter Models"):
        assert keyword in text, f"Missing section/column '{keyword}' in readiness report"
