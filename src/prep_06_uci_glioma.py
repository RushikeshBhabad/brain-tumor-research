"""Dataset 6: UCI #759 Glioma Grading Clinical & Mutation Features (TCGA-LGG / TCGA-GBM)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from src.download import download_file, extract_zip
from src.preprocess_common import (
    CollinearAndConstantDropper,
    DataFrameRobustScaler,
    ID_COLS,
    MissingFlagAndMedianImputer,
    PercentileWinsorizer,
    build_group_cv_folds,
    build_patient_grouped_train_val_test,
    to_snake_case,
)

GENE_COLS = [
    "IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16", "PIK3CA", "NF1", "PIK3R1",
    "FUBP1", "RB1", "NOTCH1", "BCOR", "CSMD3", "SMARCA4", "GRIN2A", "IDH2", "FAT4", "PDGFRA",
]


class RaceOneHotEncoder(BaseEstimator, TransformerMixin):
    """Train-fitted one-hot encoder for the 'race' categorical column."""

    def __init__(self, col: str = "race"):
        self.col = col

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RaceOneHotEncoder":
        df = pd.DataFrame(X)
        vals = df[self.col].astype(str).str.strip().str.lower()
        # Treat placeholders as explicit missing -> imputed/mapped to 'unknown'
        clean = vals.replace({"--": "unknown", "not reported": "unknown", "nan": "unknown", "": "unknown"})
        self.categories_ = sorted(clean.unique())
        self.numeric_cols_ = [c for c in df.columns if c != self.col]
        self.ohe_cols_ = [f"race_{to_snake_case(cat)}" for cat in self.categories_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)
        num_df = df[self.numeric_cols_].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        vals = df[self.col].astype(str).str.strip().str.lower()
        clean = vals.replace({"--": "unknown", "not reported": "unknown", "nan": "unknown", "": "unknown"})
        ohe_data = {
            f"race_{to_snake_case(cat)}": (clean == cat).astype(np.float64).to_numpy()
            for cat in self.categories_
        }
        ohe_df = pd.DataFrame(ohe_data, index=df.index)
        return pd.concat([num_df.reset_index(drop=True), ohe_df.reset_index(drop=True)], axis=1)


def _parse_age_years(val: Any) -> float:
    """Parse '51 years 108 days' or numeric string into float years."""
    s = str(val).strip().lower()
    if s in ("", "--", "not reported", "nan", "none"):
        return np.nan
    m = re.search(r"(\d+)\s*year", s)
    years = float(m.group(1)) if m else None
    m_d = re.search(r"(\d+)\s*day", s)
    days = float(m_d.group(1)) if m_d else 0.0
    if years is not None:
        return round(years + days / 365.25, 4)
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_gender(val: Any) -> float:
    s = str(val).strip().lower()
    if s == "male":
        return 0.0
    if s == "female":
        return 1.0
    return np.nan


def _parse_mutation(val: Any) -> float:
    s = str(val).strip().upper()
    if s == "MUTATED":
        return 1.0
    if s == "NOT_MUTATED":
        return 0.0
    return np.nan


def run(
    dataset_cfg: Dict[str, Any],
    pipeline_cfg: Dict[str, Any],
    raw_root: Path,
    processed_root: Path,
    audit: Dict[str, Any],
) -> Dict[str, Any]:
    ds_id = dataset_cfg["id"]
    raw_dir = raw_root / ds_id
    out_dir = processed_root / ds_id
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "uci_759_glioma_grading.zip"

    dl_entry = download_file(dataset_cfg["uci_zip_url"], zip_path, timeout=120)
    audit["datasets"][ds_id] = {
        "status": "downloaded" if dl_entry["error"] is None else "download_failed",
        "files": [dl_entry],
    }
    if dl_entry["error"] is not None:
        raise RuntimeError(f"[{ds_id}] Download failed: {dl_entry['error']}")

    extract_dir = raw_dir / "extracted"
    if not list(extract_dir.rglob("*.csv")):
        extract_zip(zip_path, extract_dir)

    raw_csv = extract_dir / "TCGA_GBM_LGG_Mutations_all.csv"
    num_csv = extract_dir / "TCGA_InfoWithGrade.csv"
    raw_df = pd.read_csv(raw_csv)
    num_df_ref = pd.read_csv(num_csv) if num_csv.exists() else pd.DataFrame()

    # Use TCGA_GBM_LGG_Mutations_all.csv to preserve real Case_ID and Primary_Diagnosis
    # Drop the 4 placeholder rows where Grade/Gender/Primary_Diagnosis are all '--'
    raw_df = raw_df[raw_df["Grade"].isin(["LGG", "GBM"])].copy()
    raw_df = raw_df[raw_df["Primary_Diagnosis"].astype(str).str.strip() != "--"].copy()
    raw_df = raw_df.reset_index(drop=True)

    # Deduplicate exact Case_ID duplicates if any
    n_before = len(raw_df)
    raw_df = raw_df.drop_duplicates(subset=["Case_ID"]).reset_index(drop=True)
    n_dup_cases = n_before - len(raw_df)

    # Map multiclass Primary_Diagnosis -> secondary target_tumour_type
    diag_clean = raw_df["Primary_Diagnosis"].astype(str).str.strip().apply(to_snake_case)
    diag_cats = sorted(diag_clean.unique())
    diag_map = {cat: idx for idx, cat in enumerate(diag_cats)}

    # Build sidecar metadata (keeps Project & Primary_Diagnosis strictly OUT of features!)
    meta_df = pd.DataFrame(
        {
            "subject_id": raw_df["Case_ID"].astype(str),
            "record_id": raw_df["Case_ID"].astype(str),
            "project": raw_df["Project"].astype(str),
            "primary_diagnosis": raw_df["Primary_Diagnosis"].astype(str),
            "grade_str": raw_df["Grade"].astype(str),
        }
    )
    meta_df.to_csv(out_dir / "metadata.csv", index=False)

    # Build feature DataFrame (NO Project, Primary_Diagnosis, or Case_ID as features!)
    feat_df = pd.DataFrame(
        {
            "gender": raw_df["Gender"].apply(_parse_gender),
            "age_at_diagnosis": raw_df["Age_at_diagnosis"].apply(_parse_age_years),
            "race": raw_df["Race"].astype(str).str.strip().str.lower().replace(
                {"--": "unknown", "not reported": "unknown", "": "unknown"}
            ),
        }
    )
    for g in GENE_COLS:
        feat_df[g.lower()] = raw_df[g].apply(_parse_mutation)

    gene_lower = [g.lower() for g in GENE_COLS]
    gene_mat = feat_df[gene_lower].fillna(0.0).to_numpy(dtype=np.float64)

    # Domain-engineered molecular features
    feat_df["total_mutation_count"] = np.sum(gene_mat, axis=1)
    feat_df["idh_any_mutated"] = ((feat_df["idh1"] == 1) | (feat_df["idh2"] == 1)).astype(np.float64)
    feat_df["idh_tp53_atrx_triad"] = (
        feat_df["idh_any_mutated"] + feat_df["tp53"].fillna(0.0) + feat_df["atrx"].fillna(0.0)
    )
    feat_df["pten_egfr_gbm_signal"] = (
        feat_df["pten"].fillna(0.0) + feat_df["egfr"].fillna(0.0)
    )
    feat_df["cic_fubp1_oligo_signal"] = (
        feat_df["cic"].fillna(0.0) + feat_df["fubp1"].fillna(0.0)
    )

    df_all = pd.DataFrame(
        {
            "dataset_id": ds_id,
            "subject_id": raw_df["Case_ID"].astype(str),
            "record_id": raw_df["Case_ID"].astype(str),
            "source_condition": dataset_cfg["source_condition"],
        }
    )
    df_all = pd.concat([df_all, feat_df], axis=1)
    df_all["target_tumour_grade"] = (raw_df["Grade"] == "GBM").astype(int)
    df_all["target_tumour_type"] = diag_clean.map(diag_map).astype(int)

    raw_input_cols = list(feat_df.columns)
    target_cols = ["target_tumour_grade", "target_tumour_type"]
    primary_target = "target_tumour_grade"

    # Enforce zero leakage columns
    for lc in ("project", "primary_diagnosis", "case_id"):
        assert lc not in [c.lower() for c in raw_input_cols], f"Leakage column found: {lc}"

    random_seed = int(pipeline_cfg.get("random_seed", 42))
    n_splits = int(pipeline_cfg.get("n_splits", 5))
    ratios = (
        float(pipeline_cfg["split_ratios"]["train"]),
        float(pipeline_cfg["split_ratios"]["val"]),
        float(pipeline_cfg["split_ratios"]["test"]),
    )
    miss_ind_thr = float(pipeline_cfg.get("missing_indicator_threshold", 0.02))
    lo_pct, hi_pct = [float(x) for x in pipeline_cfg.get("winsorize_percentiles", [1.0, 99.0])]
    corr_thr = float(pipeline_cfg.get("collinearity_threshold", 0.999))

    # Patient-grouped 5-fold CV fold_id
    fold_ids, effective_folds, cv_strategy = build_group_cv_folds(
        y=df_all[primary_target],
        groups=df_all["subject_id"],
        n_splits=n_splits,
        random_seed=random_seed,
    )
    df_full = df_all.copy()
    df_full["fold_id"] = fold_ids
    df_full.to_csv(out_dir / "full_clean.csv", index=False)

    # Fixed patient-grouped 70/15/15 split
    train_raw, val_raw, test_raw, split_method = build_patient_grouped_train_val_test(
        df=df_all,
        target_col=primary_target,
        group_col="subject_id",
        ratios=ratios,
        random_seed=random_seed,
    )

    tr_s = set(train_raw["subject_id"])
    va_s = set(val_raw["subject_id"])
    te_s = set(test_raw["subject_id"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    # Fit train-only one-hot encoder + imputer + winsorizer + collinear dropper
    raw_pipe = Pipeline(
        steps=[
            ("race_ohe", RaceOneHotEncoder(col="race")),
            ("imputer", MissingFlagAndMedianImputer(indicator_threshold=miss_ind_thr)),
            ("winsorizer", PercentileWinsorizer(lower_pct=lo_pct, upper_pct=hi_pct)),
            ("collinear_dropper", CollinearAndConstantDropper(threshold=corr_thr)),
        ]
    )
    X_tr_clean = raw_pipe.fit_transform(train_raw[raw_input_cols], train_raw[primary_target])
    X_va_clean = raw_pipe.transform(val_raw[raw_input_cols])
    X_te_clean = raw_pipe.transform(test_raw[raw_input_cols])
    final_feat_cols = list(X_tr_clean.columns)

    def _save_split(meta_part: pd.DataFrame, X_part: pd.DataFrame, fname: str) -> None:
        out_df = pd.concat(
            [
                meta_part[ID_COLS].reset_index(drop=True),
                X_part.reset_index(drop=True),
                meta_part[target_cols].reset_index(drop=True),
            ],
            axis=1,
        )
        out_df.to_csv(out_dir / fname, index=False)

    _save_split(train_raw, X_tr_clean, "train_raw_clean.csv")
    _save_split(val_raw, X_va_clean, "val_raw_clean.csv")
    _save_split(test_raw, X_te_clean, "test_raw_clean.csv")

    scaler = DataFrameRobustScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_clean)
    X_va_scaled = scaler.transform(X_va_clean)
    X_te_scaled = scaler.transform(X_te_clean)

    _save_split(train_raw, X_tr_scaled, "train_scaled.csv")
    _save_split(val_raw, X_va_scaled, "val_scaled.csv")
    _save_split(test_raw, X_te_scaled, "test_scaled.csv")

    full_preprocessor = Pipeline(
        steps=[
            ("race_ohe", raw_pipe.named_steps["race_ohe"]),
            ("imputer", raw_pipe.named_steps["imputer"]),
            ("winsorizer", raw_pipe.named_steps["winsorizer"]),
            ("collinear_dropper", raw_pipe.named_steps["collinear_dropper"]),
            ("scaler", scaler),
        ]
    )
    joblib.dump(full_preprocessor, out_dir / "preprocessor.joblib")

    y_train = train_raw[primary_target].to_numpy()
    uniq_classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=uniq_classes, y=y_train)
    class_weights = {str(c): round(float(w), 6) for c, w in zip(uniq_classes, weights)}

    def _cc(s: pd.Series) -> Dict[str, int]:
        vc = s.value_counts().sort_index()
        return {str(k): int(v) for k, v in vc.items()}

    imp_step: MissingFlagAndMedianImputer = raw_pipe.named_steps["imputer"]
    drop_step: CollinearAndConstantDropper = raw_pipe.named_steps["collinear_dropper"]

    stats: Dict[str, Any] = {
        "dataset_id": ds_id,
        "title": dataset_cfg["title"],
        "category": dataset_cfg["category"],
        "source_condition": dataset_cfg["source_condition"],
        "modality": dataset_cfg["modality"],
        "home_accessible": False,
        "has_healthy_controls": False,
        "status": "ready",
        "primary_target": primary_target,
        "target_columns": target_cols,
        "target_label_maps": {
            "target_tumour_grade": {"0": "LGG", "1": "GBM"},
            "target_tumour_type": {str(v): k for k, v in diag_map.items()},
        },
        "id_columns": ID_COLS,
        "n_rows_total": int(len(df_full)),
        "n_unique_subjects": int(df_full["subject_id"].nunique()),
        "n_features_raw_input": int(len(raw_input_cols)),
        "n_features_final": int(len(final_feat_cols)),
        "feature_columns_raw_input": raw_input_cols,
        "feature_columns_final": final_feat_cols,
        "missing_indicator_columns": [f"{c}_was_missing" for c in imp_step.indicator_cols_],
        "dropped_high_missing_columns": [],
        "dropped_zero_variance_global": [],
        "dropped_zero_variance_train": drop_step.dropped_zero_variance_,
        "dropped_collinear_train": drop_step.dropped_collinear_,
        "n_duplicates_dropped": int(n_dup_cases),
        "extra_feature_subsets": {
            "mutations_only_20_genes": [g for g in gene_lower if g in final_feat_cols],
            "clinical_plus_engineered": [
                c for c in final_feat_cols
                if c not in gene_lower
            ],
        },
        "cv_strategy": cv_strategy,
        "cv_n_splits": int(effective_folds),
        "split_method": split_method,
        "split_summary": {
            "train": {"rows": int(len(train_raw)), "subjects": int(len(tr_s)), "class_counts": _cc(train_raw[primary_target])},
            "val": {"rows": int(len(val_raw)), "subjects": int(len(va_s)), "class_counts": _cc(val_raw[primary_target])},
            "test": {"rows": int(len(test_raw)), "subjects": int(len(te_s)), "class_counts": _cc(test_raw[primary_target])},
        },
        "class_balance_overall": _cc(df_full[primary_target]),
        "class_weights_train": class_weights,
        "fold_class_counts": {
            f"fold_{int(fid)}": _cc(df_full.loc[df_full["fold_id"] == fid, primary_target])
            for fid in sorted(df_full["fold_id"].unique())
        },
        "recommended_calibration": "sigmoid",
        "recommended_models": dataset_cfg.get("recommended_models", []),
        "target_metric_benchmark": pipeline_cfg.get("target_metric_benchmark", {}),
        "extra_metadata": {
            "has_healthy_controls": False,
            "source_file_used": "TCGA_GBM_LGG_Mutations_all.csv",
            "reference_complete_case_rows": int(len(num_df_ref)) if not num_df_ref.empty else None,
            "dropped_placeholder_grade_rows": 4,
            "excluded_leakage_columns": ["Project", "Primary_Diagnosis", "Case_ID"],
            "race_onehot_categories_fit_on_train": raw_pipe.named_steps["race_ohe"].categories_,
            "sidecar_metadata_csv": "metadata.csv",
            "note": "Non-imaging TCGA glioma clinical + somatic mutation panel (laboratory benchmark, not home-collected).",
        },
    }

    with open(out_dir / "schema_and_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    audit["datasets"][ds_id]["status"] = "ready"
    audit["datasets"][ds_id]["n_rows"] = int(len(df_full))
    return stats
