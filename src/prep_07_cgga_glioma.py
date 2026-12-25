"""Dataset 7: CGGA Glioma mRNA-seq Cohort (mRNAseq_693 + mRNAseq_325) with strict cohort split & train-only gene selection."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from src.download import download_file
from src.preprocess_common import (
    CollinearAndConstantDropper,
    DataFrameRobustScaler,
    ID_COLS,
    MissingFlagAndMedianImputer,
    PercentileWinsorizer,
    build_group_cv_folds,
    to_snake_case,
)

WHO_GRADE_MAP = {"WHO II": 0, "WHO III": 1, "WHO IV": 2}


def _read_zip_tsv(zip_path: Path) -> pd.DataFrame:
    """Read the first non-MACOSX .txt TSV file from a zip archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m.filename for m in zf.infolist()
            if not m.is_dir() and "__MACOSX" not in m.filename and not Path(m.filename).name.startswith("._") and m.filename.lower().endswith(".txt")
        ]
        if not members:
            raise RuntimeError(f"No .txt file found inside {zip_path}")
        raw_bytes = zf.read(members[0])
    return pd.read_csv(io.BytesIO(raw_bytes), sep="\t", low_memory=False)


def _load_cohort(clin_zip: Path, expr_zip: Path, cohort_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and inner-join clinical + transposed log2(RSEM+1) expression matrices on CGGA_ID."""
    clin = _read_zip_tsv(clin_zip)
    clin["CGGA_ID"] = clin["CGGA_ID"].astype(str).str.strip()
    clin = clin[clin["Grade"].isin(WHO_GRADE_MAP.keys())].copy()
    clin = clin.drop_duplicates(subset=["CGGA_ID"]).reset_index(drop=True)

    expr = _read_zip_tsv(expr_zip)
    gene_col = expr.columns[0]
    expr[gene_col] = expr[gene_col].astype(str).str.strip()
    expr = expr.drop_duplicates(subset=[gene_col]).set_index(gene_col)
    expr.columns = [str(c).strip() for c in expr.columns]

    common_ids = [cid for cid in clin["CGGA_ID"].tolist() if cid in expr.columns]
    clin = clin[clin["CGGA_ID"].isin(common_ids)].reset_index(drop=True)
    clin["cohort_name"] = cohort_name

    # Transpose to (samples x genes) and apply log2(max(x, 0) + 1)
    expr_sub = expr[common_ids].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    expr_t = expr_sub.T.astype(np.float32)
    expr_t = np.log2(np.maximum(expr_t, 0.0) + 1.0)
    expr_t.index.name = "CGGA_ID"
    return clin, expr_t


def _encode_clinical_and_molecular(clin: pd.DataFrame) -> pd.DataFrame:
    """Encode safe pre-operative clinical & molecular columns (zero post-op/outcome leakage)."""
    gender_s = clin["Gender"].astype(str).str.strip().str.lower()
    gender_num = gender_s.map({"male": 0.0, "female": 1.0})

    prs_s = clin["PRS_type"].astype(str).str.strip().str.lower()
    idh_s = clin["IDH_mutation_status"].astype(str).str.strip().str.lower()
    codel_s = clin["1p19q_codeletion_status"].astype(str).str.strip().str.lower()
    mgmt_s = clin["MGMTp_methylation_status"].astype(str).str.strip().str.lower()

    return pd.DataFrame(
        {
            "age": pd.to_numeric(clin["Age"], errors="coerce").to_numpy(dtype=np.float64),
            "gender": pd.to_numeric(gender_num, errors="coerce").to_numpy(dtype=np.float64),
            "prs_is_recurrent": (prs_s == "recurrent").to_numpy(dtype=np.float64),
            "prs_is_secondary": (prs_s == "secondary").to_numpy(dtype=np.float64),
            "idh_mutation_status": idh_s.map({"wildtype": 0.0, "mutant": 1.0}).to_numpy(dtype=np.float64),
            "codeletion_1p19q_status": codel_s.map({"non-codel": 0.0, "codel": 1.0}).to_numpy(dtype=np.float64),
            "mgmtp_methylation_status": mgmt_s.map({"un-methylated": 0.0, "methylated": 1.0}).to_numpy(dtype=np.float64),
        }
    )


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

    mirror_base = dataset_cfg["mirror_base_url"]
    files_map = dataset_cfg["cgga_files"]
    dl_entries: List[Dict[str, Any]] = []
    local_paths: Dict[str, Path] = {}

    for key, rel in files_map.items():
        fname = rel.split("/")[-1]
        dest = raw_dir / fname
        entry = download_file(mirror_base + rel, dest, timeout=240)
        dl_entries.append(entry)
        local_paths[key] = dest
        if entry["error"] is not None:
            audit["datasets"][ds_id] = {"status": "download_failed", "files": dl_entries}
            raise RuntimeError(f"[{ds_id}] Failed downloading {fname}: {entry['error']}")

    audit["datasets"][ds_id] = {
        "status": "downloaded",
        "primary_portal_note": (
            "Official www.cgga.org.cn returned HTTP 503 ('Under Maintenance') at probe time; "
            "downloaded unmodified official CGGA 20200506 archives from open HuggingFace mirror mj0jpgg/tcga_cptac_cgga."
        ),
        "files": dl_entries,
    }

    clin_693, expr_693 = _load_cohort(
        local_paths["mrnaseq_693_clinical"], local_paths["mrnaseq_693_rsem"], "mRNAseq_693"
    )
    clin_325, expr_325 = _load_cohort(
        local_paths["mrnaseq_325_clinical"], local_paths["mrnaseq_325_rsem"], "mRNAseq_325"
    )

    # Verify strict zero CGGA_ID overlap across internal (693) and external (325) cohorts
    ids_693 = set(clin_693["CGGA_ID"])
    ids_325 = set(clin_325["CGGA_ID"])
    overlap = ids_693 & ids_325
    assert len(overlap) == 0, f"[{ds_id}] Overlapping CGGA_IDs between cohorts: {list(overlap)[:10]}"

    # Intersect common genes across both cohorts
    common_genes = sorted(set(expr_693.columns) & set(expr_325.columns))
    expr_693 = expr_693[common_genes]
    expr_325 = expr_325[common_genes]

    # Align clinical order to expression index
    clin_693 = clin_693.set_index("CGGA_ID").loc[expr_693.index].reset_index()
    clin_325 = clin_325.set_index("CGGA_ID").loc[expr_325.index].reset_index()

    # Combine sidecar metadata (Histology, OS, Censor, Chemo, Radio strictly OUTSIDE features!)
    meta_all = pd.concat([clin_693, clin_325], axis=0, ignore_index=True)
    meta_all.rename(columns={"CGGA_ID": "subject_id"}).to_csv(out_dir / "metadata.csv", index=False)

    # Targets
    y_who_693 = clin_693["Grade"].map(WHO_GRADE_MAP).astype(int).to_numpy()
    y_high_693 = (y_who_693 == 2).astype(int)
    y_who_325 = clin_325["Grade"].map(WHO_GRADE_MAP).astype(int).to_numpy()
    y_high_325 = (y_who_325 == 2).astype(int)

    random_seed = int(pipeline_cfg.get("random_seed", 42))
    n_splits = int(pipeline_cfg.get("n_splits", 5))
    val_ratio = float(dataset_cfg.get("internal_val_ratio", 0.20))
    top_k = int(dataset_cfg.get("top_k_genes", 200))

    # Internal patient-grouped 5-fold CV on mRNAseq_693 (external mRNAseq_325 marked fold_id = -1)
    fold_693, effective_folds, cv_strategy = build_group_cv_folds(
        y=pd.Series(y_high_693),
        groups=clin_693["CGGA_ID"],
        n_splits=n_splits,
        random_seed=random_seed,
    )
    fold_325 = np.full(len(clin_325), -1, dtype=int)

    # Fixed internal 80/20 stratified split inside mRNAseq_693; mRNAseq_325 is held out strictly as external test
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=random_seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(clin_693)), y_high_693))

    # === TRAIN-ONLY HIGH-DIMENSIONAL GENE SELECTION (ZERO LEAKAGE!) ===
    X_tr_genes = expr_693.iloc[tr_idx].to_numpy(dtype=np.float64)
    y_tr_high = y_high_693[tr_idx]

    gene_stds = np.std(X_tr_genes, axis=0)
    nonzero_mask = gene_stds > 1e-4
    cand_genes = [g for g, keep in zip(common_genes, nonzero_mask) if keep]
    X_tr_cand = X_tr_genes[:, nonzero_mask]

    with np.errstate(all="ignore"):
        f_scores, p_vals = f_classif(X_tr_cand, y_tr_high)
    f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0, neginf=0.0)
    p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)

    top_idx = np.argsort(f_scores)[::-1][:top_k]
    selected_genes_orig = [cand_genes[i] for i in top_idx]
    gene_rename = {g: f"gene_{to_snake_case(g)}" for g in selected_genes_orig}
    # Ensure uniqueness in case two gene symbols normalize similarly
    seen_gn: Dict[str, int] = {}
    selected_genes_snake: List[str] = []
    for g in selected_genes_orig:
        base = gene_rename[g]
        if base not in seen_gn:
            seen_gn[base] = 0
            selected_genes_snake.append(base)
        else:
            seen_gn[base] += 1
            uniq = f"{base}_{seen_gn[base]}"
            gene_rename[g] = uniq
            selected_genes_snake.append(uniq)

    pd.DataFrame(
        {
            "rank": np.arange(1, len(selected_genes_orig) + 1),
            "gene_symbol": selected_genes_orig,
            "feature_name": selected_genes_snake,
            "train_anova_f_score": f_scores[top_idx],
            "train_p_value": p_vals[top_idx],
        }
    ).to_csv(out_dir / "selected_genes_train_only.csv", index=False)

    # Assemble feature tables for 693 & 325 using ONLY safe pre-op/molecular covariates + 200 train-selected genes
    cm_693 = _encode_clinical_and_molecular(clin_693).reset_index(drop=True)
    cm_325 = _encode_clinical_and_molecular(clin_325).reset_index(drop=True)
    g_693 = expr_693[selected_genes_orig].rename(columns=gene_rename).reset_index(drop=True).astype(np.float64)
    g_325 = expr_325[selected_genes_orig].rename(columns=gene_rename).reset_index(drop=True).astype(np.float64)

    feat_cols = list(cm_693.columns) + list(g_693.columns)
    target_cols = ["target_tumour_grade_high", "target_tumour_grade_who"]
    primary_target = "target_tumour_grade_high"

    def _assemble(clin_part: pd.DataFrame, cm_part: pd.DataFrame, g_part: pd.DataFrame, y_h: np.ndarray, y_w: np.ndarray, folds: np.ndarray) -> pd.DataFrame:
        ids = pd.DataFrame(
            {
                "dataset_id": ds_id,
                "subject_id": clin_part["CGGA_ID"].astype(str).values,
                "record_id": clin_part["CGGA_ID"].astype(str).values,
                "source_condition": dataset_cfg["source_condition"],
            }
        )
        tgs = pd.DataFrame(
            {
                "target_tumour_grade_high": y_h,
                "target_tumour_grade_who": y_w,
            }
        )
        out = pd.concat([ids, cm_part.reset_index(drop=True), g_part.reset_index(drop=True), tgs], axis=1)
        out["fold_id"] = folds
        return out

    df_693 = _assemble(clin_693, cm_693, g_693, y_high_693, y_who_693, fold_693)
    df_325 = _assemble(clin_325, cm_325, g_325, y_high_325, y_who_325, fold_325)
    df_full = pd.concat([df_693, df_325], axis=0, ignore_index=True)
    df_full.to_csv(out_dir / "full_clean.csv", index=False)

    train_raw = df_693.iloc[tr_idx].drop(columns=["fold_id"]).reset_index(drop=True)
    val_raw = df_693.iloc[va_idx].drop(columns=["fold_id"]).reset_index(drop=True)
    test_raw = df_325.drop(columns=["fold_id"]).reset_index(drop=True)

    tr_s = set(train_raw["subject_id"])
    va_s = set(val_raw["subject_id"])
    te_s = set(test_raw["subject_id"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    # Fit preprocessing strictly on TRAIN (mRNAseq_693 80% split)
    miss_ind_thr = float(pipeline_cfg.get("missing_indicator_threshold", 0.02))
    lo_pct, hi_pct = [float(x) for x in pipeline_cfg.get("winsorize_percentiles", [1.0, 99.0])]
    corr_thr = float(pipeline_cfg.get("collinearity_threshold", 0.999))

    raw_pipe = Pipeline(
        steps=[
            ("imputer", MissingFlagAndMedianImputer(indicator_threshold=miss_ind_thr)),
            ("winsorizer", PercentileWinsorizer(lower_pct=lo_pct, upper_pct=hi_pct)),
            ("collinear_dropper", CollinearAndConstantDropper(threshold=corr_thr)),
        ]
    )
    X_tr_clean = raw_pipe.fit_transform(train_raw[feat_cols], train_raw[primary_target])
    X_va_clean = raw_pipe.transform(val_raw[feat_cols])
    X_te_clean = raw_pipe.transform(test_raw[feat_cols])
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

    preop_cols = ["age", "gender", "prs_is_recurrent", "prs_is_secondary"]
    clin_mol_cols = preop_cols + ["idh_mutation_status", "codeletion_1p19q_status", "mgmtp_methylation_status"]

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
            "target_tumour_grade_high": {"0": "WHO_II_or_III_lower_grade", "1": "WHO_IV_GBM"},
            "target_tumour_grade_who": {"0": "WHO_II", "1": "WHO_III", "2": "WHO_IV"},
        },
        "id_columns": ID_COLS,
        "n_rows_total": int(len(df_full)),
        "n_unique_subjects": int(df_full["subject_id"].nunique()),
        "n_features_raw_input": int(len(feat_cols)),
        "n_features_final": int(len(final_feat_cols)),
        "feature_columns_raw_input": feat_cols,
        "feature_columns_final": final_feat_cols,
        "missing_indicator_columns": [f"{c}_was_missing" for c in imp_step.indicator_cols_],
        "dropped_high_missing_columns": [],
        "dropped_zero_variance_global": [],
        "dropped_zero_variance_train": drop_step.dropped_zero_variance_,
        "dropped_collinear_train": drop_step.dropped_collinear_,
        "extra_feature_subsets": {
            "preop_clinical_only": [c for c in preop_cols if c in final_feat_cols],
            "clinical_plus_molecular_subset": [c for c in clin_mol_cols if c in final_feat_cols],
            "expression_only_200_genes_subset": [c for c in selected_genes_snake if c in final_feat_cols],
            "preop_plus_expression_200_subset": [c for c in preop_cols + selected_genes_snake if c in final_feat_cols],
        },
        "cv_strategy": f"{cv_strategy}_on_mRNAseq_693_external_test_mRNAseq_325_fold_-1",
        "cv_n_splits": int(effective_folds),
        "split_method": "strict_cohort_split_693_train_val_80_20_external_325_test",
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
            "n_common_genes_before_selection": int(len(common_genes)),
            "n_genes_passing_train_variance": int(np.sum(nonzero_mask)),
            "n_genes_selected_train_only": int(len(selected_genes_orig)),
            "gene_selection_method": "log2(RSEM+1) -> train-only std>1e-4 -> train-only SelectKBest(f_classif, k=200)",
            "internal_cohort": "CGGA mRNAseq_693 (692 labeled)",
            "external_test_cohort": "CGGA mRNAseq_325 (321 labeled, fold_id=-1)",
            "excluded_leakage_columns": ["Histology", "OS", "Censor", "Radio_status", "Chemo_status"],
            "cgga_mirror_note": audit["datasets"][ds_id]["primary_portal_note"],
            "sidecar_metadata_csv": "metadata.csv",
            "selected_genes_csv": "selected_genes_train_only.csv",
            "note": "Non-imaging Chinese glioma RNA-seq + clinical cohort (laboratory benchmark, not home-collected).",
        },
    }

    with open(out_dir / "schema_and_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    audit["datasets"][ds_id]["status"] = "ready"
    audit["datasets"][ds_id]["n_rows_combined"] = int(len(df_full))
    return stats
