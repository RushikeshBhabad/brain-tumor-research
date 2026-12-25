"""Dataset 4: Daphnet Freezing of Gait (UCI #245) acquisition & vectorized FFT/Freeze-Index features."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.download import download_file, extract_zip
from src.preprocess_common import standardize_and_export

SENSOR_NAMES = ["ankle", "thigh", "trunk"]
AXES = ["x", "y", "z", "mag"]


def _vectorized_channel_features(
    windows: np.ndarray, prefix: str, fs: float = 64.0
) -> Dict[str, np.ndarray]:
    """Compute time-domain and FFT/Freeze-Index features for shape (N_win, win_len)."""
    w = windows.astype(np.float64, copy=False)
    n_win, win_len = w.shape

    mean_v = np.mean(w, axis=1)
    centered = w - mean_v[:, None]
    var_v = np.mean(centered * centered, axis=1)
    std_v = np.sqrt(var_v)
    rms_v = np.sqrt(np.mean(w * w, axis=1))
    q25, q75 = np.percentile(w, [25, 75], axis=1)
    iqr_v = q75 - q25
    min_v = np.min(w, axis=1)
    max_v = np.max(w, axis=1)

    # Bias-adjusted skewness and excess kurtosis (vectorized, safe for std==0)
    safe_std = np.where(std_v > 1e-12, std_v, 1.0)
    z = centered / safe_std[:, None]
    m3 = np.mean(z ** 3, axis=1)
    m4 = np.mean(z ** 4, axis=1)
    if win_len > 2:
        skew_factor = np.sqrt(win_len * (win_len - 1.0)) / (win_len - 2.0)
        skew_v = np.where(std_v > 1e-12, skew_factor * m3, 0.0)
    else:
        skew_v = np.zeros(n_win)
    if win_len > 3:
        kurt_v = np.where(
            std_v > 1e-12,
            ((win_len - 1.0) / ((win_len - 2.0) * (win_len - 3.0))) * ((win_len + 1.0) * m4 - 3.0 * (win_len - 1.0)),
            0.0,
        )
    else:
        kurt_v = np.zeros(n_win)

    # Zero-crossing rate on mean-centered signal
    signs = np.signbit(centered)
    zcr_v = np.where(
        std_v > 1e-12,
        np.sum(signs[:, 1:] != signs[:, :-1], axis=1) / max(1, win_len - 1),
        0.0,
    )

    # Vectorized rFFT power spectral density
    fft_vals = np.fft.rfft(centered, axis=1)
    psd = (np.abs(fft_vals) ** 2) / max(1, win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / fs)

    ac_mask = freqs > 0.0
    ac_freqs = freqs[ac_mask]
    ac_psd = psd[:, ac_mask]
    ac_sum = np.sum(ac_psd, axis=1)
    dom_idx = np.argmax(ac_psd, axis=1)
    dom_freq = np.where(ac_sum > 1e-12, ac_freqs[dom_idx], 0.0)

    safe_ac_sum = np.where(ac_sum > 1e-12, ac_sum, 1.0)
    p_norm = ac_psd / safe_ac_sum[:, None]
    spec_ent = np.where(
        ac_sum > 1e-12,
        -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1) / np.log2(len(ac_freqs)),
        0.0,
    )

    loco_mask = (freqs >= 0.5) & (freqs < 3.0)
    freeze_mask = (freqs >= 3.0) & (freqs <= 8.0)
    p_loco = (
        np.trapezoid(psd[:, loco_mask], freqs[loco_mask], axis=1)
        if np.sum(loco_mask) >= 2
        else np.sum(psd[:, loco_mask], axis=1)
    )
    p_freeze = (
        np.trapezoid(psd[:, freeze_mask], freqs[freeze_mask], axis=1)
        if np.sum(freeze_mask) >= 2
        else np.sum(psd[:, freeze_mask], axis=1)
    )
    freeze_idx = p_freeze / (p_loco + 1e-8)

    return {
        f"{prefix}_mean": mean_v,
        f"{prefix}_std": std_v,
        f"{prefix}_rms": rms_v,
        f"{prefix}_iqr": iqr_v,
        f"{prefix}_min": min_v,
        f"{prefix}_max": max_v,
        f"{prefix}_skew": skew_v,
        f"{prefix}_kurtosis": kurt_v,
        f"{prefix}_zcr": zcr_v,
        f"{prefix}_dom_fft_freq": dom_freq,
        f"{prefix}_spectral_entropy": spec_ent,
        f"{prefix}_power_loco_0_5_3hz": p_loco,
        f"{prefix}_power_freeze_3_8hz": p_freeze,
        f"{prefix}_freeze_index": freeze_idx,
    }


def _extract_windows_from_session(
    session_path: Path,
    fs: float = 64.0,
    window_sec: float = 2.0,
    overlap: float = 0.50,
    freeze_ratio_thr: float = 0.50,
) -> pd.DataFrame:
    """Parse one Daphnet SxxRyy.txt session file into a vectorized feature DataFrame."""
    m = re.match(r"^(S\d{2})R(\d{2})$", session_path.stem.upper())
    subject_id = m.group(1) if m else session_path.stem
    session_id = session_path.stem.upper()

    raw = np.loadtxt(session_path, dtype=np.float64)
    # Drop non-experiment rows (annotation == 0)
    raw = raw[(raw[:, 10] == 1) | (raw[:, 10] == 2)]
    if raw.shape[0] == 0:
        return pd.DataFrame()

    win_len = int(round(fs * window_sec))
    step = max(1, int(round(win_len * (1.0 - overlap))))

    # Break into contiguous segments where timestamp gap <= 100 ms
    gaps = np.where(np.diff(raw[:, 0]) > 100.0)[0] + 1
    segments = np.split(raw, gaps, axis=0)

    win_list: List[np.ndarray] = []
    for seg in segments:
        if seg.shape[0] < win_len:
            continue
        views = np.lib.stride_tricks.sliding_window_view(seg, window_shape=win_len, axis=0)
        # views shape: (n_possible, n_cols, win_len) -> stride by `step`
        sub = views[::step]
        win_list.append(sub)

    if not win_list:
        return pd.DataFrame()

    all_w = np.concatenate(win_list, axis=0)  # (N_win, 11, win_len)
    n_win = all_w.shape[0]
    freeze_frac = np.mean(all_w[:, 10, :] == 2, axis=1)
    labels = (freeze_frac > freeze_ratio_thr).astype(int)

    cols_dict: Dict[str, Any] = {
        "subject_id": [subject_id] * n_win,
        "record_id": [f"{session_id}_W{i:05d}" for i in range(n_win)],
    }

    for s_idx, s_name in enumerate(SENSOR_NAMES):
        base = 1 + s_idx * 3
        x = all_w[:, base, :]
        y = all_w[:, base + 1, :]
        z = all_w[:, base + 2, :]
        mag = np.sqrt(x * x + y * y + z * z)
        for a_name, sig in zip(AXES, (x, y, z, mag)):
            cols_dict.update(_vectorized_channel_features(sig, f"{s_name}_{a_name}", fs=fs))

    cols_dict["target_neuro_abnormality"] = labels
    return pd.DataFrame(cols_dict)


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
    zip_path = raw_dir / "daphnet_freezing_of_gait.zip"

    dl_entry = download_file(dataset_cfg["uci_zip_url"], zip_path, timeout=180)
    audit["datasets"][ds_id] = {
        "status": "downloaded" if dl_entry["error"] is None else "download_failed",
        "files": [dl_entry],
    }
    if dl_entry["error"] is not None:
        raise RuntimeError(f"[{ds_id}] Download failed: {dl_entry['error']}")

    extract_dir = raw_dir / "extracted"
    if not list(extract_dir.rglob("S*R*.txt")):
        extract_zip(zip_path, extract_dir)

    session_files = sorted(extract_dir.rglob("S*R*.txt"))
    if not session_files:
        raise RuntimeError(f"[{ds_id}] No SxxRyy.txt session files found after unzip.")

    fs = float(dataset_cfg.get("sampling_rate_hz", 64))
    win_sec = float(dataset_cfg.get("window_seconds", 2.0))
    overlap = float(dataset_cfg.get("window_overlap", 0.50))
    freeze_thr = float(dataset_cfg.get("freeze_ratio_threshold", 0.50))

    frames: List[pd.DataFrame] = []
    for sf in session_files:
        sdf = _extract_windows_from_session(
            sf, fs=fs, window_sec=win_sec, overlap=overlap, freeze_ratio_thr=freeze_thr
        )
        if not sdf.empty:
            frames.append(sdf)

    df = pd.concat(frames, axis=0, ignore_index=True)
    pocket_subset = [
        c for c in df.columns if c.startswith("thigh_") or c.startswith("trunk_")
    ]

    stats = standardize_and_export(
        df_raw=df,
        dataset_cfg=dataset_cfg,
        pipeline_cfg=pipeline_cfg,
        output_dir=out_dir,
        target_cols=["target_neuro_abnormality"],
        primary_target="target_neuro_abnormality",
        target_label_maps={
            "target_neuro_abnormality": {"0": "normal_walking", "1": "freezing_of_gait"}
        },
        extra_feature_subsets={"smartphone_pocket_subset": pocket_subset},
        extra_metadata={
            "n_session_files": len(session_files),
            "sampling_rate_hz": fs,
            "window_seconds": win_sec,
            "window_overlap": overlap,
            "freeze_ratio_threshold": freeze_thr,
            "note": "Parkinson's gait anomaly benchmark (not brain tumour labels).",
        },
    )
    audit["datasets"][ds_id]["status"] = "ready"
    audit["datasets"][ds_id]["n_session_files"] = len(session_files)
    audit["datasets"][ds_id]["n_windows"] = int(len(df))
    return stats
