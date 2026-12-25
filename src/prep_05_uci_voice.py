"""Dataset 5: Oxford Parkinson's Disease Voice Detection (UCI #174)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.download import download_file
from src.preprocess_common import standardize_and_export


def _parse_subject_id(name_val: str) -> str:
    """Extract subject ID from UCI voice clip name, e.g. phon_R01_S01_1 -> S01."""
    m = re.search(r"(S\d+)", str(name_val), flags=re.I)
    return m.group(1).upper() if m else str(name_val)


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
    data_path = raw_dir / "parkinsons.data"

    dl_entry = download_file(dataset_cfg["data_url"], data_path, timeout=60)
    audit["datasets"][ds_id] = {
        "status": "downloaded" if dl_entry["error"] is None else "download_failed",
        "files": [dl_entry],
    }
    if dl_entry["error"] is not None:
        raise RuntimeError(f"[{ds_id}] Download failed: {dl_entry['error']}")

    df = pd.read_csv(data_path)
    df["subject_id"] = df["name"].apply(_parse_subject_id)
    df["record_id"] = df["name"].astype(str)
    df["target_neuro_abnormality"] = df["status"].astype(int)

    # Drop exact collinear duplicates per spec + original id/target columns
    drop_cols = ["name", "status"] + list(dataset_cfg.get("drop_collinear_cols", ["Jitter:DDP", "Shimmer:DDA"]))
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Engineer domain-specific acoustic ratios & nonlinear composite features
    fo = df["MDVP:Fo(Hz)"].replace(0, np.nan)
    fhi = df["MDVP:Fhi(Hz)"]
    flo = df["MDVP:Flo(Hz)"]
    df["pitch_range_ratio"] = (fhi - flo) / fo
    df["pitch_fhi_fo_ratio"] = fhi / fo
    df["pitch_flo_fo_ratio"] = flo / fo
    df["hnr_to_nhr_ratio"] = df["HNR"] / (df["NHR"] + 1e-6)
    df["jitter_shimmer_product"] = df["MDVP:Jitter(%)"] * df["MDVP:Shimmer"]
    df["nonlinear_complexity_index"] = df["RPDE"] * df["DFA"] * df["PPE"]
    df["spread_product"] = df["spread1"] * df["spread2"]
    df["ppe_d2_interaction"] = df["PPE"] * df["D2"]

    robust_subset = list(dataset_cfg.get("home_mic_robust_features", ["rpde", "dfa", "spread1", "spread2", "d2", "ppe"]))

    stats = standardize_and_export(
        df_raw=df,
        dataset_cfg=dataset_cfg,
        pipeline_cfg=pipeline_cfg,
        output_dir=out_dir,
        target_cols=["target_neuro_abnormality"],
        primary_target="target_neuro_abnormality",
        target_label_maps={
            "target_neuro_abnormality": {"0": "healthy_control", "1": "parkinsons"}
        },
        extra_feature_subsets={"home_mic_robust_features": robust_subset},
        extra_metadata={
            "dropped_explicit_collinear": dataset_cfg.get("drop_collinear_cols", []),
            "note": "Parkinson's sustained-vowel voice benchmark (not brain tumour labels).",
        },
    )
    audit["datasets"][ds_id]["status"] = "ready"
    return stats
