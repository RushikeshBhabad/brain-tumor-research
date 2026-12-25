"""Standardized, leakage-free preprocessing utilities for all 5 datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight

ID_COLS = ["dataset_id", "subject_id", "record_id", "source_condition"]


def to_snake_case(name: str) -> str:
    """Convert any column name into clean lowercase snake_case."""
    s = str(name).strip()
    s = s.replace("%", "_pct").replace("/", "_per_").replace(":", "_")
    s = re.sub(r"[\(\)\[\]\{\}]", "_", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    if not s:
        s = "col"
    if s[0].isdigit():
        s = f"f_{s}"
    return s


def make_unique_columns(cols: Sequence[str]) -> List[str]:
    """Deduplicate column names after snake_case normalization."""
    seen: Dict[str, int] = {}
    out: List[str] = []
    for c in cols:
        if c not in seen:
            seen[c] = 0
            out.append(c)
        else:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
    return out


class MissingFlagAndMedianImputer(BaseEstimator, TransformerMixin):
    """Train-fitted median imputer with binary <col>_was_missing indicators."""

    def __init__(self, indicator_threshold: float = 0.02):
        self.indicator_threshold = indicator_threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingFlagAndMedianImputer":
        df = self._to_df(X)
        self.feature_names_in_ = list(df.columns)
        miss_rate = df.isna().mean()
        self.indicator_cols_ = [
            c for c in self.feature_names_in_ if float(miss_rate[c]) > self.indicator_threshold
        ]
        self.imputer_ = SimpleImputer(strategy="median")
        # Guard against an all-NaN column in train (should already be dropped, safe fallback to 0.0)
        filled_df = df.copy()
        for c in filled_df.columns:
            if filled_df[c].isna().all():
                filled_df[c] = 0.0
        self.imputer_.fit(filled_df.values)
        self.feature_names_out_ = self.feature_names_in_ + [
            f"{c}_was_missing" for c in self.indicator_cols_
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._to_df(X)[self.feature_names_in_].copy()
        df = df.replace([np.inf, -np.inf], np.nan)
        indicators = {
            f"{c}_was_missing": df[c].isna().astype(np.float64) for c in self.indicator_cols_
        }
        imputed = self.imputer_.transform(df.values)
        out = pd.DataFrame(imputed, columns=self.feature_names_in_, index=df.index)
        if indicators:
            ind_df = pd.DataFrame(indicators, index=df.index)
            out = pd.concat([out, ind_df], axis=1)
        return out

    def _to_df(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        cols = getattr(self, "feature_names_in_", [f"f_{i}" for i in range(np.asarray(X).shape[1])])
        return pd.DataFrame(X, columns=cols)


class PercentileWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric columns to train-fitted [low, high] percentile bounds."""

    def __init__(self, lower_pct: float = 1.0, upper_pct: float = 99.0, skip_suffix: str = "_was_missing"):
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct
        self.skip_suffix = skip_suffix

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PercentileWinsorizer":
        df = pd.DataFrame(X)
        self.feature_names_in_ = list(df.columns)
        self.lower_bounds_: Dict[str, float] = {}
        self.upper_bounds_: Dict[str, float] = {}
        for c in self.feature_names_in_:
            if self.skip_suffix and c.endswith(self.skip_suffix):
                continue
            vals = df[c].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            lo, hi = np.percentile(vals, [self.lower_pct, self.upper_pct])
            self.lower_bounds_[c] = float(lo)
            self.upper_bounds_[c] = float(hi)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)[self.feature_names_in_].copy()
        for c, lo in self.lower_bounds_.items():
            hi = self.upper_bounds_[c]
            df[c] = df[c].clip(lower=lo, upper=hi)
        return df


class CollinearAndConstantDropper(BaseEstimator, TransformerMixin):
    """Drop zero-variance and near-exact collinear features (|r| >= threshold) fit on train."""

    def __init__(self, threshold: float = 0.999, skip_suffix: str = "_was_missing"):
        self.threshold = threshold
        self.skip_suffix = skip_suffix

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CollinearAndConstantDropper":
        df = pd.DataFrame(X)
        self.feature_names_in_ = list(df.columns)
        drop_zero: List[str] = []
        keep_candidates: List[str] = []
        for c in self.feature_names_in_:
            if self.skip_suffix and c.endswith(self.skip_suffix):
                keep_candidates.append(c)
                continue
            if float(np.nanstd(df[c].to_numpy(dtype=np.float64))) <= 1e-12:
                drop_zero.append(c)
            else:
                keep_candidates.append(c)

        numeric_for_corr = [
            c for c in keep_candidates if not (self.skip_suffix and c.endswith(self.skip_suffix))
        ]
        drop_collinear: List[str] = []
        if len(numeric_for_corr) > 1:
            corr = df[numeric_for_corr].corr().abs().fillna(0.0)
            upper = np.triu(corr.to_numpy(), k=1)
            cols_arr = numeric_for_corr
            dropped_set = set()
            for j in range(len(cols_arr)):
                if cols_arr[j] in dropped_set:
                    continue
                if np.any(upper[:j, j] >= self.threshold):
                    # Check only against non-dropped earlier columns
                    for i in range(j):
                        if cols_arr[i] not in dropped_set and upper[i, j] >= self.threshold:
                            dropped_set.add(cols_arr[j])
                            drop_collinear.append(cols_arr[j])
                            break

        self.dropped_zero_variance_ = drop_zero
        self.dropped_collinear_ = drop_collinear
        drop_all = set(drop_zero) | set(drop_collinear)
        self.keep_cols_ = [c for c in self.feature_names_in_ if c not in drop_all]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)
        return df[self.keep_cols_].copy()


class DataFrameRobustScaler(BaseEstimator, TransformerMixin):
    """RobustScaler wrapper that preserves pandas DataFrame column names and indices."""

    def __init__(self):
        self.scaler_ = RobustScaler()

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DataFrameRobustScaler":
        df = pd.DataFrame(X)
        self.feature_names_in_ = list(df.columns)
        self.scaler_.fit(df.values)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)[self.feature_names_in_]
        arr = self.scaler_.transform(df.values)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame(arr, columns=self.feature_names_in_, index=df.index)


def build_group_cv_folds(
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    random_seed: int = 42,
) -> Tuple[np.ndarray, int, str]:
    """Generate patient-grouped stratified CV folds with graceful small-cohort fallback."""
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups).astype(str)
    unique_groups = np.unique(g_arr)
    classes, counts = np.unique(y_arr, return_counts=True)

    # Count unique groups per class
    groups_per_class = {
        c: len(np.unique(g_arr[y_arr == c])) for c in classes
    }
    min_groups_per_class = min(groups_per_class.values()) if groups_per_class else 0
    effective_splits = min(n_splits, len(unique_groups))

    fold_ids = np.full(len(y_arr), -1, dtype=int)
    if effective_splits >= 2 and min_groups_per_class >= 2:
        cv_splits = min(effective_splits, min_groups_per_class)
        sgkf = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=random_seed)
        for fold, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(y_arr)), y_arr, g_arr)):
            fold_ids[val_idx] = fold
        strategy = f"StratifiedGroupKFold(n_splits={cv_splits})"
        return fold_ids, cv_splits, strategy

    if effective_splits >= 2:
        gkf = GroupKFold(n_splits=effective_splits)
        for fold, (_, val_idx) in enumerate(gkf.split(np.zeros(len(y_arr)), y_arr, g_arr)):
            fold_ids[val_idx] = fold
        strategy = f"GroupKFold(n_splits={effective_splits})"
        return fold_ids, effective_splits, strategy

    fold_ids[:] = 0
    return fold_ids, 1, "SingleFold(insufficient_groups)"


def build_patient_grouped_train_val_test(
    df: pd.DataFrame,
    target_col: str,
    group_col: str = "subject_id",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Split strictly by subject_id into ~70/15/15 train/val/test with every class in every split."""
    groups = df[group_col].astype(str)
    y = df[target_col]
    unique_groups = sorted(groups.unique())
    classes = sorted(y.unique())

    # Map each group to its majority class (for stratification across subjects)
    group_df = (
        df[[group_col, target_col]]
        .assign(**{group_col: groups})
        .groupby(group_col)[target_col]
        .agg(lambda s: s.value_counts().idxmax())
        .reset_index()
    )
    group_sizes = df.groupby(groups).size().to_dict()
    group_df["n_rows"] = group_df[group_col].map(group_sizes)

    n_total_rows = len(df)
    target_train = ratios[0] * n_total_rows
    target_val = ratios[1] * n_total_rows
    target_test = ratios[2] * n_total_rows

    def has_all_classes(idx_set: set) -> bool:
        present = set(y.loc[list(idx_set)].unique()) if idx_set else set()
        return all(c in present for c in classes)

    def split_valid(tr_g: List[str], va_g: List[str], te_g: List[str]) -> bool:
        if not tr_g or not va_g or not te_g:
            return False
        tr_idx = df.index[groups.isin(tr_g)]
        va_idx = df.index[groups.isin(va_g)]
        te_idx = df.index[groups.isin(te_g)]
        return (
            has_all_classes(set(tr_idx))
            and has_all_classes(set(va_idx))
            and has_all_classes(set(te_idx))
        )

    rng = np.random.default_rng(random_seed)
    best_split = None
    best_score = float("inf")

    # Try stratified greedy assignment across many deterministic shuffles
    # Ensures balanced class ratios AND row-count ratios close to 70/15/15
    class_groups = {
        c: list(group_df[group_df[target_col] == c][group_col].values) for c in classes
    }

    for attempt in range(200):
        tr_g: List[str] = []
        va_g: List[str] = []
        te_g: List[str] = []
        for c in classes:
            cg = list(class_groups[c])
            rng.shuffle(cg)
            n_cg = len(cg)
            if n_cg >= 3:
                n_val = max(1, round(n_cg * ratios[1]))
                n_test = max(1, round(n_cg * ratios[2]))
                if n_val + n_test >= n_cg:
                    n_val = 1
                    n_test = 1
                n_train = n_cg - n_val - n_test
                tr_g.extend(cg[:n_train])
                va_g.extend(cg[n_train : n_train + n_val])
                te_g.extend(cg[n_train + n_val :])
            elif n_cg == 2:
                tr_g.append(cg[0])
                te_g.append(cg[1])
            elif n_cg == 1:
                tr_g.append(cg[0])

        if not split_valid(tr_g, va_g, te_g):
            continue

        tr_rows = sum(group_sizes[g] for g in tr_g)
        va_rows = sum(group_sizes[g] for g in va_g)
        te_rows = sum(group_sizes[g] for g in te_g)

        # Penalize row proportion deviation + class proportion deviation
        row_err = (
            abs(tr_rows - target_train) / n_total_rows
            + abs(va_rows - target_val) / n_total_rows
            + abs(te_rows - target_test) / n_total_rows
        )
        overall_dist = y.value_counts(normalize=True)
        cls_err = 0.0
        for sg in (tr_g, va_g, te_g):
            sd = y[groups.isin(sg)].value_counts(normalize=True)
            for c in classes:
                cls_err += abs(float(sd.get(c, 0.0)) - float(overall_dist.get(c, 0.0)))
        score = row_err + 0.5 * cls_err
        if score < best_score:
            best_score = score
            best_split = (tr_g, va_g, te_g)

    if best_split is None:
        # Fallback: StratifiedGroupKFold with 5 folds -> 3/1/1
        fold_ids, n_eff, _ = build_group_cv_folds(y, groups, n_splits=5, random_seed=random_seed)
        if n_eff >= 3:
            va_g = sorted(groups[fold_ids == 0].unique())
            te_g = sorted(groups[fold_ids == 1].unique())
            tr_g = sorted(groups[~fold_ids.isin([0, 1])].unique() if hasattr(fold_ids, "isin") else groups[~np.isin(fold_ids, [0, 1])].unique())
            best_split = (tr_g, va_g, te_g)
            method = f"StratifiedGroupKFold_fallback(n_splits={n_eff})"
        else:
            raise ValueError(
                f"Cannot create disjoint patient-grouped train/val/test splits for {len(unique_groups)} subjects."
            )
    else:
        method = "stratified_group_split_search_70_15_15"

    tr_g, va_g, te_g = best_split
    train_df = df[groups.isin(tr_g)].reset_index(drop=True)
    val_df = df[groups.isin(va_g)].reset_index(drop=True)
    test_df = df[groups.isin(te_g)].reset_index(drop=True)
    return train_df, val_df, test_df, method


def standardize_and_export(
    df_raw: pd.DataFrame,
    dataset_cfg: Dict[str, Any],
    pipeline_cfg: Dict[str, Any],
    output_dir: Path,
    target_cols: List[str],
    primary_target: str,
    target_label_maps: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_feature_subsets: Optional[Dict[str, List[str]]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run full Section 5 leakage-free preprocessing and export all artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_id = dataset_cfg["id"]
    source_condition = dataset_cfg["source_condition"]
    forbidden = set(dataset_cfg.get("forbidden_targets", []))
    random_seed = int(pipeline_cfg.get("random_seed", 42))
    n_splits = int(pipeline_cfg.get("n_splits", 5))
    ratios = (
        float(pipeline_cfg["split_ratios"]["train"]),
        float(pipeline_cfg["split_ratios"]["val"]),
        float(pipeline_cfg["split_ratios"]["test"]),
    )
    miss_drop_thr = float(pipeline_cfg.get("missing_drop_threshold", 0.40))
    miss_ind_thr = float(pipeline_cfg.get("missing_indicator_threshold", 0.02))
    lo_pct, hi_pct = [float(x) for x in pipeline_cfg.get("winsorize_percentiles", [1.0, 99.0])]
    corr_thr = float(pipeline_cfg.get("collinearity_threshold", 0.999))
    iso_min_rows = int(pipeline_cfg.get("calibration_isotonic_min_rows", 1000))

    # Enforce hard rule: never mislabel proxy datasets
    for fcol in forbidden:
        if fcol in df_raw.columns or fcol in target_cols:
            raise ValueError(f"[{dataset_id}] Forbidden target column detected: {fcol}")

    df = df_raw.copy()
    # Ensure ID columns exist
    df["dataset_id"] = dataset_id
    df["source_condition"] = source_condition
    if "subject_id" not in df.columns:
        raise ValueError(f"[{dataset_id}] Missing required column 'subject_id'")
    df["subject_id"] = df["subject_id"].astype(str)
    if "record_id" not in df.columns:
        df["record_id"] = [f"{dataset_id}_{i:06d}" for i in range(len(df))]
    df["record_id"] = df["record_id"].astype(str)

    # Normalize feature column names to snake_case
    reserved = set(ID_COLS) | set(target_cols)
    orig_feat_cols = [c for c in df.columns if c not in reserved]
    rename_map: Dict[str, str] = {}
    new_names = make_unique_columns([to_snake_case(c) for c in orig_feat_cols])
    for old, new in zip(orig_feat_cols, new_names):
        rename_map[old] = new
    df = df.rename(columns=rename_map)
    feat_cols = [rename_map[c] for c in orig_feat_cols]

    # Coerce features to numeric and replace +/-inf with NaN
    for c in feat_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)

    # Drop rows with missing primary target
    n_before_target_drop = len(df)
    df = df.dropna(subset=[primary_target]).reset_index(drop=True)
    n_dropped_missing_target = n_before_target_drop - len(df)

    # Drop exact duplicate rows (across subject_id + features + targets)
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["subject_id"] + feat_cols + target_cols).reset_index(drop=True)
    n_duplicates_dropped = n_before_dedup - len(df)

    # Pre-split sanitization: drop >40% missing columns & global zero-variance columns
    miss_rates = df[feat_cols].isna().mean()
    dropped_high_missing = [c for c in feat_cols if float(miss_rates[c]) > miss_drop_thr]
    feat_cols = [c for c in feat_cols if c not in dropped_high_missing]

    dropped_zero_var_global = []
    keep_after_var = []
    for c in feat_cols:
        vals = df[c].dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0 or float(np.std(vals)) <= 1e-12:
            dropped_zero_var_global.append(c)
        else:
            keep_after_var.append(c)
    feat_cols = keep_after_var

    # Reorder full_clean.csv (raw sanitized features prior to train-fitted scaling)
    ordered_cols = ID_COLS + feat_cols + target_cols
    df_ordered = df[ordered_cols].copy()

    # Patient-grouped 5-fold CV fold_id
    fold_ids, effective_folds, cv_strategy = build_group_cv_folds(
        y=df_ordered[primary_target],
        groups=df_ordered["subject_id"],
        n_splits=n_splits,
        random_seed=random_seed,
    )
    df_full_clean = df_ordered.copy()
    df_full_clean["fold_id"] = fold_ids
    df_full_clean.to_csv(output_dir / "full_clean.csv", index=False)

    # Fixed patient-grouped train/val/test split (~70/15/15)
    train_raw, val_raw, test_raw, split_method = build_patient_grouped_train_val_test(
        df=df_ordered,
        target_col=primary_target,
        group_col="subject_id",
        ratios=ratios,
        random_seed=random_seed,
    )

    # Strict disjointness check
    tr_subj = set(train_raw["subject_id"].unique())
    va_subj = set(val_raw["subject_id"].unique())
    te_subj = set(test_raw["subject_id"].unique())
    assert tr_subj.isdisjoint(va_subj), f"[{dataset_id}] Train/Val subject leakage!"
    assert tr_subj.isdisjoint(te_subj), f"[{dataset_id}] Train/Test subject leakage!"
    assert va_subj.isdisjoint(te_subj), f"[{dataset_id}] Val/Test subject leakage!"

    # Fit raw-clean preprocessing pipeline strictly on TRAIN
    raw_clean_pipe = Pipeline(
        steps=[
            ("imputer", MissingFlagAndMedianImputer(indicator_threshold=miss_ind_thr)),
            ("winsorizer", PercentileWinsorizer(lower_pct=lo_pct, upper_pct=hi_pct)),
            ("collinear_dropper", CollinearAndConstantDropper(threshold=corr_thr)),
        ]
    )
    X_tr_clean = raw_clean_pipe.fit_transform(train_raw[feat_cols], train_raw[primary_target])
    X_va_clean = raw_clean_pipe.transform(val_raw[feat_cols])
    X_te_clean = raw_clean_pipe.transform(test_raw[feat_cols])

    final_feat_cols = list(X_tr_clean.columns)
    imputer_step: MissingFlagAndMedianImputer = raw_clean_pipe.named_steps["imputer"]
    dropper_step: CollinearAndConstantDropper = raw_clean_pipe.named_steps["collinear_dropper"]

    # Export unscaled clean splits
    def combine_and_save(meta_df: pd.DataFrame, X_df: pd.DataFrame, filename: str) -> None:
        out_df = pd.concat(
            [meta_df[ID_COLS].reset_index(drop=True), X_df.reset_index(drop=True), meta_df[target_cols].reset_index(drop=True)],
            axis=1,
        )
        out_df.to_csv(output_dir / filename, index=False)

    combine_and_save(train_raw, X_tr_clean, "train_raw_clean.csv")
    combine_and_save(val_raw, X_va_clean, "val_raw_clean.csv")
    combine_and_save(test_raw, X_te_clean, "test_raw_clean.csv")

    # Fit RobustScaler strictly on TRAIN features
    scaler_step = DataFrameRobustScaler()
    X_tr_scaled = scaler_step.fit_transform(X_tr_clean)
    X_va_scaled = scaler_step.transform(X_va_clean)
    X_te_scaled = scaler_step.transform(X_te_clean)

    combine_and_save(train_raw, X_tr_scaled, "train_scaled.csv")
    combine_and_save(val_raw, X_va_scaled, "val_scaled.csv")
    combine_and_save(test_raw, X_te_scaled, "test_scaled.csv")

    # Build and save single end-to-end inference preprocessor pipeline
    full_preprocessor = Pipeline(
        steps=[
            ("imputer", imputer_step),
            ("winsorizer", raw_clean_pipe.named_steps["winsorizer"]),
            ("collinear_dropper", dropper_step),
            ("scaler", scaler_step),
        ]
    )
    joblib.dump(full_preprocessor, output_dir / "preprocessor.joblib")

    # Normalize extra_feature_subsets keys to surviving final feature columns
    normalized_subsets: Dict[str, List[str]] = {}
    if extra_feature_subsets:
        for subset_name, cols in extra_feature_subsets.items():
            mapped = [rename_map.get(c, to_snake_case(c)) for c in cols]
            normalized_subsets[subset_name] = [c for c in mapped if c in final_feat_cols]

    # Compute class balance & balanced class weights strictly on TRAIN
    def class_counts_dict(s: pd.Series) -> Dict[str, int]:
        vc = s.value_counts().sort_index()
        return {str(k): int(v) for k, v in vc.items()}

    y_train = train_raw[primary_target].to_numpy()
    uniq_classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=uniq_classes, y=y_train)
    class_weights = {str(c): round(float(w), 6) for c, w in zip(uniq_classes, weights)}

    n_rows_total = len(df_full_clean)
    recommended_calibration = "isotonic" if n_rows_total > iso_min_rows else "sigmoid"

    schema_and_stats: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "title": dataset_cfg.get("title", dataset_id),
        "category": dataset_cfg.get("category"),
        "source_condition": source_condition,
        "modality": dataset_cfg.get("modality"),
        "home_accessible": bool(dataset_cfg.get("home_accessible", False)),
        "has_healthy_controls": bool(dataset_cfg.get("has_healthy_controls", True)),
        "status": "ready",
        "primary_target": primary_target,
        "target_columns": target_cols,
        "target_label_maps": target_label_maps or {},
        "id_columns": ID_COLS,
        "n_rows_total": int(n_rows_total),
        "n_unique_subjects": int(df_full_clean["subject_id"].nunique()),
        "n_features_raw_input": int(len(feat_cols)),
        "n_features_final": int(len(final_feat_cols)),
        "feature_columns_raw_input": feat_cols,
        "feature_columns_final": final_feat_cols,
        "missing_indicator_columns": [f"{c}_was_missing" for c in imputer_step.indicator_cols_],
        "dropped_high_missing_columns": dropped_high_missing,
        "dropped_zero_variance_global": dropped_zero_var_global,
        "dropped_zero_variance_train": dropper_step.dropped_zero_variance_,
        "dropped_collinear_train": dropper_step.dropped_collinear_,
        "n_rows_dropped_missing_target": int(n_dropped_missing_target),
        "n_duplicates_dropped": int(n_duplicates_dropped),
        "extra_feature_subsets": normalized_subsets,
        "cv_strategy": cv_strategy,
        "cv_n_splits": int(effective_folds),
        "split_method": split_method,
        "split_summary": {
            "train": {
                "rows": int(len(train_raw)),
                "subjects": int(len(tr_subj)),
                "class_counts": class_counts_dict(train_raw[primary_target]),
            },
            "val": {
                "rows": int(len(val_raw)),
                "subjects": int(len(va_subj)),
                "class_counts": class_counts_dict(val_raw[primary_target]),
            },
            "test": {
                "rows": int(len(test_raw)),
                "subjects": int(len(te_subj)),
                "class_counts": class_counts_dict(test_raw[primary_target]),
            },
        },
        "class_balance_overall": class_counts_dict(df_full_clean[primary_target]),
        "class_weights_train": class_weights,
        "fold_class_counts": {
            f"fold_{int(fid)}": class_counts_dict(df_full_clean.loc[df_full_clean["fold_id"] == fid, primary_target])
            for fid in sorted(df_full_clean["fold_id"].unique())
        },
        "recommended_calibration": recommended_calibration,
        "recommended_models": dataset_cfg.get("recommended_models", []),
        "target_metric_benchmark": pipeline_cfg.get(
            "target_metric_benchmark",
            {
                "accuracy_goal": 0.86,
                "primary_metrics": ["accuracy", "balanced_accuracy", "roc_auc", "brier_score"],
            },
        ),
        "extra_metadata": extra_metadata or {},
    }

    with open(output_dir / "schema_and_stats.json", "w", encoding="utf-8") as f:
        json.dump(schema_and_stats, f, indent=2)

    return schema_and_stats
