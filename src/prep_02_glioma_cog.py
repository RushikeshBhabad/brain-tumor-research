"""Dataset 2: Glioma Cognitive Performance (Figshare 9178007) acquisition & processing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.io as sio

from src.download import download_file, fetch_json
from src.preprocess_common import standardize_and_export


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
    raw_dir.mkdir(parents=True, exist_ok=True)

    article_id = dataset_cfg["figshare_article_id"]
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    meta, status, err = fetch_json(api_url)
    if meta is None:
        audit["datasets"][ds_id] = {"status": "api_failed", "http_status": status, "error": err, "files": []}
        raise RuntimeError(f"[{ds_id}] Figshare API failed ({status}): {err}")

    include_set = set(dataset_cfg.get("include_files", ["CognPerformance.mat", "ClinicalData.mat", "Sociodemographics.mat"]))
    exclude_set = set(dataset_cfg.get("exclude_files", ["connectivityAAL.mat", "Efficiency.mat"]))

    file_entries: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    for fobj in meta.get("files", []):
        fname = fobj["name"]
        if fname in exclude_set or fname not in include_set:
            skipped_files.append(fname)
            continue
        dl_url = fobj["download_url"]
        entry = download_file(dl_url, raw_dir / fname, timeout=60)
        file_entries.append(entry)
        if entry["error"] is not None:
            audit["datasets"][ds_id] = {"status": "download_failed", "files": file_entries, "skipped_files": skipped_files}
            raise RuntimeError(f"[{ds_id}] Failed to download {fname}: {entry['error']}")

    audit["datasets"][ds_id] = {
        "status": "downloaded",
        "api_url": api_url,
        "api_http_status": status,
        "files": file_entries,
        "skipped_mri_or_aux_files": skipped_files,
    }

    cogn = sio.loadmat(raw_dir / "CognPerformance.mat", squeeze_me=True)
    clin = sio.loadmat(raw_dir / "ClinicalData.mat", squeeze_me=True)
    socio = sio.loadmat(raw_dir / "Sociodemographics.mat", squeeze_me=True)

    n = len(cogn["VerbalMemory"])
    df = pd.DataFrame(
        {
            "subject_id": [f"GL_{i+1:03d}" for i in range(n)],
            "record_id": [f"GL_{i+1:03d}" for i in range(n)],
            # 7 CNS Vital Signs cognitive domains (z-scores)
            "verbal_memory": np.asarray(cogn["VerbalMemory"], dtype=np.float64),
            "visual_memory": np.asarray(cogn["VisualMemory"], dtype=np.float64),
            "processing_speed": np.asarray(cogn["ProcessingSpeed"], dtype=np.float64),
            "psychomotor_speed": np.asarray(cogn["PsychomotorSpeed"], dtype=np.float64),
            "reaction_time": np.asarray(cogn["ReactionTime"], dtype=np.float64),
            "complex_attention": np.asarray(cogn["ComplexAttention"], dtype=np.float64),
            "cognitive_flexibility": np.asarray(cogn["CognFlex"], dtype=np.float64),
            # Non-imaging home-adaptable clinical & sociodemographic covariates
            "age": np.asarray(socio["age"], dtype=np.float64),
            "education": np.asarray(socio["education"], dtype=np.float64),
            "handedness": np.asarray(socio["Handedness"], dtype=np.float64),
            "gender": np.asarray(socio["Gender"], dtype=np.float64),
            "epilepsy_status": np.asarray(clin["Epilepsy"], dtype=np.float64),
            "aed_usage": np.asarray(clin["AED"], dtype=np.float64),
        }
    )

    cog_cols = [
        "verbal_memory",
        "visual_memory",
        "processing_speed",
        "psychomotor_speed",
        "reaction_time",
        "complex_attention",
        "cognitive_flexibility",
    ]
    cog_mat = df[cog_cols].to_numpy(dtype=np.float64)

    # Row-wise engineered composite features (leakage-free)
    df["cog_global_mean"] = np.nanmean(cog_mat, axis=1)
    df["cog_global_median"] = np.nanmedian(cog_mat, axis=1)
    df["cog_global_std"] = np.nanstd(cog_mat, axis=1)
    df["cog_min_z"] = np.nanmin(cog_mat, axis=1)
    df["cog_max_z"] = np.nanmax(cog_mat, axis=1)
    df["cog_range"] = df["cog_max_z"] - df["cog_min_z"]
    df["cog_n_impaired_lt_neg1_5"] = np.sum(cog_mat < -1.5, axis=1).astype(np.float64)
    df["cog_n_impaired_lt_neg2_0"] = np.sum(cog_mat < -2.0, axis=1).astype(np.float64)

    df["memory_mean"] = df[["verbal_memory", "visual_memory"]].mean(axis=1)
    df["speed_mean"] = df[["processing_speed", "psychomotor_speed", "reaction_time"]].mean(axis=1)
    df["executive_mean"] = df[["complex_attention", "cognitive_flexibility"]].mean(axis=1)
    df["speed_to_memory_diff"] = df["speed_mean"] - df["memory_mean"]
    df["exec_to_memory_diff"] = df["executive_mean"] - df["memory_mean"]
    # Shift z-scores positively (+10) to avoid unstable division around zero
    df["speed_to_memory_ratio"] = (df["speed_mean"] + 10.0) / (df["memory_mean"] + 10.0)
    df["exec_to_speed_ratio"] = (df["executive_mean"] + 10.0) / (df["speed_mean"] + 10.0)

    # Targets:
    # ClinicalData.TumorType: 1 (n=29, mean age 38.5, 79% epilepsy) -> LGG (0)
    #                         2 (n=17, mean age 55.8, 41% epilepsy) -> HGG (1)
    raw_tt = np.asarray(clin["TumorType"], dtype=int)
    df["target_tumour_grade"] = np.where(raw_tt == 2, 1, 0).astype(int)
    df["target_has_tumour"] = np.ones(n, dtype=int)

    cog_only_cols = [c for c in df.columns if c in cog_cols or c.startswith(("cog_", "memory_", "speed_", "executive_", "exec_"))]

    stats = standardize_and_export(
        df_raw=df,
        dataset_cfg=dataset_cfg,
        pipeline_cfg=pipeline_cfg,
        output_dir=out_dir,
        target_cols=["target_tumour_grade", "target_has_tumour"],
        primary_target="target_tumour_grade",
        target_label_maps={
            "target_tumour_grade": {"0": "LGG", "1": "HGG"},
            "target_has_tumour": {"1": "confirmed_glioma"},
        },
        extra_feature_subsets={"cognitive_only_subset": cog_only_cols},
        extra_metadata={
            "has_healthy_controls": False,
            "excluded_mri_files": skipped_files,
            "excluded_mri_or_scanner_fields": ["TumorVolume", "EPIPresto"],
            "tumor_type_raw_coding_note": (
                "Raw ClinicalData.TumorType coding verified against clinical profiles: "
                "code 1 (n=29, mean age 38.5, epilepsy 79%, AED 76%) -> LGG (0); "
                "code 2 (n=17, mean age 55.8, epilepsy 41%, AED 41%) -> HGG (1). "
                "Note: all 46 patients are confirmed glioma (no healthy controls)."
            ),
            "regression_m_note": "Regression.m marks patient #22 for fMRI motion scrubbing only; retained here because cognitive data has 0 NaNs.",
        },
    )
    audit["datasets"][ds_id]["status"] = "ready"
    return stats
