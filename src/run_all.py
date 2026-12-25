"""Orchestrator for the Top-7 Open Datasets Download & Preprocessing Pipeline."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

# Allow running directly as `python src/run_all.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.download import save_audit
from src import (
    prep_01_qwn_nir,
    prep_02_glioma_cog,
    prep_03_newhandpd,
    prep_04_daphnet,
    prep_05_uci_voice,
    prep_06_uci_glioma,
    prep_07_cgga_glioma,
)

MODULES = {
    "01_qwn_nir_brain_tumour": prep_01_qwn_nir,
    "02_glioma_cognitive": prep_02_glioma_cog,
    "03_newhandpd_drawing": prep_03_newhandpd,
    "04_daphnet_gait_imu": prep_04_daphnet,
    "05_uci_voice_acoustics": prep_05_uci_voice,
    "06_uci_glioma_grading_759": prep_06_uci_glioma,
    "07_cgga_glioma_cohort": prep_07_cgga_glioma,
}


def generate_readiness_report(
    summaries: List[Dict[str, Any]],
    report_path: Path,
) -> None:
    """Write reports/dataset_readiness_report.md summarizing all 7 datasets."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Top-7 Open Datasets Readiness Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Summary Table",
        "",
        "| Dataset ID | Category | Home-Accessible | Status | Rows | Unique Subjects | Final Features | Class Balance (Overall) | CV Strategy | Calibration |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for s in summaries:
        if s.get("status") != "ready":
            lines.append(
                f"| `{s['dataset_id']}` | - | - | `{s.get('status', 'error')}` | - | - | - | - | - | - |"
            )
            continue
        bal = ", ".join(f"{k}: {v}" for k, v in s.get("class_balance_overall", {}).items())
        lines.append(
            f"| `{s['dataset_id']}` | `{s.get('category')}` | "
            f"{'Yes' if s.get('home_accessible') else 'No (Lab)'} | `ready` | "
            f"{s['n_rows_total']} | {s['n_unique_subjects']} | {s['n_features_final']} | "
            f"{bal} | `{s['cv_strategy']}` | `{s['recommended_calibration']}` |"
        )

    lines.extend(["", "## Per-Dataset Details & Recommended Starter Models", ""])
    for s in summaries:
        ds_id = s["dataset_id"]
        lines.append(f"### `{ds_id}` — {s.get('title', ds_id)}")
        if s.get("status") != "ready":
            lines.append(f"- **Status:** `{s.get('status')}`")
            if s.get("error"):
                lines.append(f"- **Error:** `{s['error']}`")
            lines.append("")
            continue

        lines.extend(
            [
                f"- **Primary Target:** `{s['primary_target']}` ({s.get('target_label_maps', {}).get(s['primary_target'], {})})",
                f"- **Source Condition:** `{s['source_condition']}` | **Modality:** `{s.get('modality')}`",
                f"- **Has Healthy Controls:** `{s.get('has_healthy_controls')}`",
                f"- **Rows / Unique Subjects:** `{s['n_rows_total']}` rows across `{s['n_unique_subjects']}` unique `subject_id`s",
                f"- **Feature Counts:** `{s['n_features_raw_input']}` raw input -> `{s['n_features_final']}` final (dropped collinear: `{len(s.get('dropped_collinear_train', []))}`, dropped >40% missing: `{len(s.get('dropped_high_missing_columns', []))}`, dropped zero-var: `{len(s.get('dropped_zero_variance_global', [])) + len(s.get('dropped_zero_variance_train', []))}`, missing indicators: `{len(s.get('missing_indicator_columns', []))}`)",
                f"- **Split Breakdown (`{s['split_method']}`):**",
                f"  - `train`: {s['split_summary']['train']['rows']} rows, {s['split_summary']['train']['subjects']} subjects, classes `{s['split_summary']['train']['class_counts']}`",
                f"  - `val`: {s['split_summary']['val']['rows']} rows, {s['split_summary']['val']['subjects']} subjects, classes `{s['split_summary']['val']['class_counts']}`",
                f"  - `test`: {s['split_summary']['test']['rows']} rows, {s['split_summary']['test']['subjects']} subjects, classes `{s['split_summary']['test']['class_counts']}`",
                f"- **Train Balanced Class Weights:** `{s['class_weights_train']}`",
                f"- **Calibration & Goal:** `{s['recommended_calibration']}` | Target accuracy benchmark: `{s['target_metric_benchmark']['accuracy_goal']:.0%}` (`{', '.join(s['target_metric_benchmark']['primary_metrics'])}`)",
                f"- **Recommended Starter Models:** {', '.join(f'`{m}`' for m in s.get('recommended_models', []))}",
            ]
        )
        if s.get("extra_feature_subsets"):
            sub_str = ", ".join(f"`{k}` ({len(v)} cols)" for k, v in s["extra_feature_subsets"].items())
            lines.append(f"- **Extra Feature Subsets:** {sub_str}")
        note = s.get("extra_metadata", {}).get("note")
        if note:
            lines.append(f"- **Scientific Safeguard Note:** {note}")
        lines.append("")

    lines.extend(
        [
            "## Scientific Safeguard Reminder",
            "",
            "- Only **`01_qwn_nir_brain_tumour`**, **`02_glioma_cognitive`**, **`06_uci_glioma_grading_759`**, and **`07_cgga_glioma_cohort`** contain true confirmed brain tumour labels.",
            "- **`03_newhandpd_drawing`**, **`04_daphnet_gait_imu`**, and **`05_uci_voice_acoustics`** are Parkinson's neurological proxy benchmarks (`target_neuro_abnormality`). They validate the home-sensor ML pipeline — **not** brain tumour detection.",
            "- **External-cohort evaluation notes:** evaluate `01_qwn_nir_brain_tumour` separately on its 49-row `external_samples` (`metadata.csv: site_id == 'external_validation'`), and note that `07_cgga_glioma_cohort`'s `test` split is the entire independent `mRNAseq_325` cohort (`fold_id == -1`).",
            "- Always evaluate using patient-grouped **`fold_id`** (`StratifiedGroupKFold`) and report **Balanced Accuracy**, **ROC-AUC**, and **Brier Score** alongside raw Accuracy.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Top-7 Open Datasets Download & Preprocessing Pipeline")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config" / "datasets.yaml"))
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of dataset IDs to run")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pipeline_cfg = cfg["pipeline"]
    raw_root = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_root = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    audit_path = reports_dir / "download_audit.json"
    report_path = reports_dir / "dataset_readiness_report.md"

    audit: Dict[str, Any] = {
        "project_name": pipeline_cfg["project_name"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }

    summaries: List[Dict[str, Any]] = []
    selected = set(args.only) if args.only else set(cfg["datasets"].keys())

    for ds_id, ds_cfg in cfg["datasets"].items():
        if ds_id not in selected:
            continue
        mod = MODULES[ds_id]
        print(f"\n=== Running {ds_id} ===", flush=True)
        try:
            stats = mod.run(
                dataset_cfg=ds_cfg,
                pipeline_cfg=pipeline_cfg,
                raw_root=raw_root,
                processed_root=processed_root,
                audit=audit,
            )
            summaries.append(stats)
            print(
                f"  -> {ds_id}: status={stats.get('status')} "
                f"rows={stats.get('n_rows_total')} "
                f"subjects={stats.get('n_unique_subjects')} "
                f"features={stats.get('n_features_final')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> ERROR in {ds_id}: {type(exc).__name__}: {exc}", flush=True)
            audit["datasets"].setdefault(ds_id, {})["status"] = "failed"
            audit["datasets"][ds_id]["error"] = f"{type(exc).__name__}: {exc}"
            summaries.append({"dataset_id": ds_id, "title": ds_cfg.get("title"), "status": "failed", "error": str(exc)})
        finally:
            save_audit(audit, audit_path)

    generate_readiness_report(summaries, report_path)
    print(f"\nAudit written to: {audit_path}")
    print(f"Readiness report written to: {report_path}")


if __name__ == "__main__":
    main()
