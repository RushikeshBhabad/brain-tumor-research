"""Dataset 1: QWN/NIR MPLB Brain Tumour Plasma (Zenodo concept 17343532 / 21602413 / 23364299)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import docx
import numpy as np
import pandas as pd
from numbers_parser import Document
from scipy.stats import skew

from src.download import download_file, extract_zip, fetch_json
from src.preprocess_common import standardize_and_export

METRIC_SUFFIXES = [
    "dwl_star",
    "dint_star",
    "dintratio_percent",
    "ddeltaE",
    "dwl",
    "dint",
]

TUMOUR_TYPE_MAP = {
    "non_tumour": 0,
    "glioma": 1,
    "meningioma": 2,
    "pituitary_adenoma": 3,
    "schwannoma": 4,
}


def _read_numbers_table(path: Path) -> pd.DataFrame:
    doc = Document(str(path))
    tb = doc.sheets[0].tables[0]
    rows = tb.rows(values_only=True)
    header = [str(h).strip() if h is not None else f"unnamed_{i}" for i, h in enumerate(rows[0])]
    return pd.DataFrame(rows[1:], columns=header)


def _norm_diagnosis(val: Any) -> Tuple[str, str]:
    """Return (canonical_5class, raw_normalized)."""
    raw = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    raw = re.sub(r"_+", "_", raw)
    if raw in ("non_tumor", "non_tumour", "healthy", "control", "normal"):
        return "non_tumour", raw
    if raw in ("glioblastoma", "gbm"):
        return "glioma", "glioblastoma"
    if raw == "glioma":
        return "glioma", raw
    if raw == "meningioma":
        return "meningioma", raw
    if "pituitary" in raw:
        return "pituitary_adenoma", "pituitary_adenoma"
    if "schwannoma" in raw:
        return "schwannoma", raw
    return raw, raw


def _discover_best_zenodo_release(record_ids: List[int]) -> Dict[str, Any]:
    """Query Zenodo API + versions endpoint to locate the latest release with processed data."""
    discovered: Dict[int, Dict[str, Any]] = {}
    readme_record: Dict[str, Any] | None = None

    for rid in record_ids:
        rec, status, err = fetch_json(f"https://zenodo.org/api/records/{rid}")
        if rec is None:
            continue
        discovered[int(rec["id"])] = rec
        files = [f.get("key", "") for f in rec.get("files", [])]
        if files == ["README.docx"]:
            readme_record = rec

        versions_url = rec.get("links", {}).get("versions")
        if versions_url:
            vdata, _, _ = fetch_json(versions_url)
            if vdata:
                for hit in vdata.get("hits", {}).get("hits", []):
                    discovered[int(hit["id"])] = hit

    # Prefer the highest record ID that exposes processed/tabular/zip files beyond README.docx
    candidates = []
    for rid, rec in discovered.items():
        fkeys = [f.get("key", "").lower() for f in rec.get("files", [])]
        has_processed = any("processed" in k or "csv" in k or "xlsx" in k or "labels" in k for k in fkeys)
        if has_processed:
            candidates.append((rid, rec))
    candidates.sort(key=lambda x: x[0], reverse=True)

    return {
        "best_record": candidates[0][1] if candidates else None,
        "readme_record": readme_record,
        "all_versions_seen": {
            str(rid): [f.get("key") for f in rec.get("files", [])]
            for rid, rec in sorted(discovered.items(), reverse=True)
        },
    }


def _extract_docx_text(docx_path: Path) -> str:
    try:
        d = docx.Document(str(docx_path))
        return "\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
    except Exception as exc:
        return f"<failed to parse docx: {exc}>"


def _add_cross_sensor_features(df: pd.DataFrame, sensor_cols: List[str]) -> pd.DataFrame:
    """Compute row-wise cross-sensor summary stats per nanosensor delta metric."""
    new_cols: Dict[str, np.ndarray] = {}
    for suf in METRIC_SUFFIXES:
        matched = [
            c for c in sensor_cols
            if c.replace(" ", "").lower().endswith(f"_{suf.lower()}")
        ]
        # Exclude _star variants from non-star suffixes
        if suf in ("dwl", "dint"):
            matched = [c for c in matched if not c.lower().endswith(f"_{suf}_star")]
        if len(matched) < 3:
            continue
        mat = df[matched].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            new_cols[f"all_sensors_{suf}_mean"] = np.nanmean(mat, axis=1)
            new_cols[f"all_sensors_{suf}_std"] = np.nanstd(mat, axis=1)
            new_cols[f"all_sensors_{suf}_median"] = np.nanmedian(mat, axis=1)
            new_cols[f"all_sensors_{suf}_min"] = np.nanmin(mat, axis=1)
            new_cols[f"all_sensors_{suf}_max"] = np.nanmax(mat, axis=1)
            new_cols[f"all_sensors_{suf}_iqr"] = np.nanpercentile(mat, 75, axis=1) - np.nanpercentile(mat, 25, axis=1)
            new_cols[f"all_sensors_{suf}_skew"] = np.array(
                [float(skew(row[np.isfinite(row)], bias=False)) if np.sum(np.isfinite(row)) > 3 and np.nanstd(row) > 1e-12 else 0.0 for row in mat],
                dtype=np.float64,
            )
    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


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

    rec_ids = list(dataset_cfg.get("zenodo_record_ids", [21602413, 17343533]))
    disc = _discover_best_zenodo_release(rec_ids)
    best_rec = disc["best_record"]
    readme_rec = disc["readme_record"]

    file_entries: List[Dict[str, Any]] = []
    skipped_large_archives: List[Dict[str, Any]] = []
    readme_text = ""

    # Download README.docx from 21602413 for audit transparency
    if readme_rec is not None:
        for fobj in readme_rec.get("files", []):
            if fobj.get("key") == "README.docx":
                rpath = raw_dir / f"README_{readme_rec['id']}.docx"
                entry = download_file(fobj["links"]["self"], rpath, timeout=60)
                file_entries.append(entry)
                if entry["error"] is None:
                    readme_text = _extract_docx_text(rpath)

    if best_rec is None:
        audit["datasets"][ds_id] = {
            "status": "awaiting_manual_spectral_file",
            "versions_seen": disc["all_versions_seen"],
            "readme_excerpt": readme_text[:1000],
            "files": file_entries,
        }
        return {"dataset_id": ds_id, "status": "awaiting_manual_spectral_file"}

    # Download compact processed/labels/corrections/scripts archives (skip 1 GB raw spectral archive)
    for fobj in best_rec.get("files", []):
        key = fobj.get("key", "")
        size = int(fobj.get("size", 0))
        dl_url = fobj.get("links", {}).get("self", "")
        if size > 100 * 1024 * 1024:
            skipped_large_archives.append({"key": key, "size_bytes": size, "reason": "skipped_raw_1gb_archive_using_processed_tables"})
            continue
        safe_name = key.replace(" ", "_")
        dest = raw_dir / safe_name
        entry = download_file(dl_url, dest, timeout=120)
        file_entries.append(entry)
        if entry["error"] is not None:
            audit["datasets"][ds_id] = {
                "status": "download_failed",
                "record_id": best_rec["id"],
                "files": file_entries,
            }
            raise RuntimeError(f"[{ds_id}] Failed downloading {key}: {entry['error']}")

    audit["datasets"][ds_id] = {
        "status": "downloaded",
        "selected_zenodo_record_id": int(best_rec["id"]),
        "concept_record_id": best_rec.get("conceptrecid"),
        "versions_seen": disc["all_versions_seen"],
        "readme_21602413_text": readme_text,
        "skipped_large_archives": skipped_large_archives,
        "files": file_entries,
    }

    extract_dir = raw_dir / "extracted"
    for zname in ("processed_data.zip", "Labels.zip", "Plate_Corrections_for_Data.zip", "Python.zip"):
        zp = raw_dir / zname
        if zp.exists():
            extract_zip(zp, extract_dir)

    ml_path = next(extract_dir.rglob("*all_sensors_for_ML_deltas_median_combined.numbers"), None)
    ext_path = next(extract_dir.rglob("*external_samples.numbers"), None)
    lbl_path = next(extract_dir.rglob("*Labels_upload.numbers"), None)

    if ml_path is None:
        audit["datasets"][ds_id]["status"] = "awaiting_manual_spectral_file"
        return {"dataset_id": ds_id, "status": "awaiting_manual_spectral_file"}

    ml_df = _read_numbers_table(ml_path)
    ext_df = _read_numbers_table(ext_path) if ext_path is not None else pd.DataFrame()
    lbl_df = _read_numbers_table(lbl_path).dropna(subset=["Number"]).reset_index(drop=True) if lbl_path is not None else pd.DataFrame()

    # Exact 126 spectral delta features shared across internal and external tables
    meta_ignore_ml = {"Order", "Class", "Tumor Type", "Sample_ID", "Source"}
    sensor_cols = [c for c in ml_df.columns if c not in meta_ignore_ml and not c.startswith("unnamed_")]

    # Build internal NYU cohort frame
    int_feat = ml_df[sensor_cols].apply(pd.to_numeric, errors="coerce")
    int_tt_pairs = ml_df["Tumor Type"].apply(_norm_diagnosis)
    int_meta = pd.DataFrame(
        {
            "subject_id": [f"NYU_{i+1:04d}" for i in range(len(ml_df))],
            "record_id": [f"NYU_{i+1:04d}" for i in range(len(ml_df))],
            "site_id": "NYU_internal",
            "raw_tumor_type": [p[1] for p in int_tt_pairs],
            "canon_tumor_type": [p[0] for p in int_tt_pairs],
        }
    )

    # Build external validation cohort frame (49 samples)
    frames = [pd.concat([int_meta, int_feat.reset_index(drop=True)], axis=1)]
    if not ext_df.empty:
        ext_feat = ext_df[sensor_cols].apply(pd.to_numeric, errors="coerce")
        ext_tt_pairs = ext_df["Tumor Type"].apply(_norm_diagnosis)
        ext_sids = ext_df["Sample_ID"].astype(str).str.strip().tolist() if "Sample_ID" in ext_df.columns else [f"EXT_{i+1:04d}" for i in range(len(ext_df))]
        ext_meta = pd.DataFrame(
            {
                "subject_id": [f"EXT_{sid}" for sid in ext_sids],
                "record_id": [f"EXT_{i+1:04d}_{sid}" for i, sid in enumerate(ext_sids)],
                "site_id": "external_validation",
                "raw_tumor_type": [p[1] for p in ext_tt_pairs],
                "canon_tumor_type": [p[0] for p in ext_tt_pairs],
            }
        )
        frames.append(pd.concat([ext_meta, ext_feat.reset_index(drop=True)], axis=1))

    combined = pd.concat(frames, axis=0, ignore_index=True)

    # Save sidecar metadata (kept strictly OUT of ML features to avoid site/batch leakage)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined[["record_id", "subject_id", "site_id", "raw_tumor_type", "canon_tumor_type"]].to_csv(
        out_dir / "metadata.csv", index=False
    )

    # Verify Labels_upload inventory (note: ml table is sorted by Tumor Type, so NOT 1:1 row-aligned by Order!)
    plate_inventory: Dict[str, Any] = {}
    if not lbl_df.empty and "Plate" in lbl_df.columns:
        plate_inventory = {
            "n_rows": int(len(lbl_df)),
            "unique_plates": sorted([int(x) for x in lbl_df["Plate"].dropna().unique()]),
            "diagnosis_counts_labels_file": lbl_df["Diagnosis"].apply(lambda x: _norm_diagnosis(x)[0]).value_counts().to_dict(),
            "alignment_note": (
                "Labels_upload.numbers lists sample order by Number 1..690, whereas "
                "all_sensors_for_ML_deltas_median_combined.numbers stores rows grouped by Tumor Type "
                "with verified Class and Tumor Type columns embedded. Plate/Folder IDs were therefore "
                "NOT joined onto ML rows to prevent misaligned batch metadata."
            ),
        }

    # Build model DataFrame (no site_id / batch metadata as features!)
    model_df = combined[["subject_id", "record_id"] + sensor_cols].copy()
    model_df = _add_cross_sensor_features(model_df, sensor_cols)
    model_df["target_has_tumour"] = (combined["canon_tumor_type"] != "non_tumour").astype(int)
    model_df["target_tumour_type"] = combined["canon_tumor_type"].map(TUMOUR_TYPE_MAP).astype(int)

    stats = standardize_and_export(
        df_raw=model_df,
        dataset_cfg=dataset_cfg,
        pipeline_cfg=pipeline_cfg,
        output_dir=out_dir,
        target_cols=["target_has_tumour", "target_tumour_type"],
        primary_target="target_has_tumour",
        target_label_maps={
            "target_has_tumour": {"0": "non_tumour", "1": "intracranial_tumour"},
            "target_tumour_type": {str(v): k for k, v in TUMOUR_TYPE_MAP.items()},
        },
        extra_feature_subsets={
            "raw_126_sensor_features": sensor_cols,
        },
        extra_metadata={
            "selected_zenodo_record_id": int(best_rec["id"]),
            "n_internal_nyu_samples": int(len(ml_df)),
            "n_external_samples": int(len(ext_df)),
            "external_glioblastoma_mapped_to": "glioma (WHO Grade IV glioma; exact raw label preserved in metadata.csv)",
            "raw_tumor_type_counts": combined["raw_tumor_type"].value_counts().to_dict(),
            "canon_tumor_type_counts": combined["canon_tumor_type"].value_counts().to_dict(),
            "plate_inventory": plate_inventory,
            "site_split_metadata_csv": "metadata.csv",
            "note": "Confirmed intracranial tumour plasma nanosensor benchmark (laboratory, not home-collected).",
        },
    )
    audit["datasets"][ds_id]["status"] = "ready"
    audit["datasets"][ds_id]["n_samples_combined"] = int(len(combined))
    return stats
