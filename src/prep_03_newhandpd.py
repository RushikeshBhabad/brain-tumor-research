"""Dataset 3: NewHandPD (Official UNESP Mirror) drawing image & smart-pen kinematic features."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from skimage.morphology import skeletonize

from src.download import download_file, extract_zip
from src.preprocess_common import standardize_and_export


def _parse_drawing_identity(filename: str, is_patient: bool, fallback_task: str) -> Tuple[str, str, int]:
    """Parse canonical (subject_id, task_type, trial_num) avoiding H/PD ID collisions."""
    stem = Path(filename).stem
    lower = stem.lower()

    if "sp" in lower:
        task = "spiral"
    elif "mea" in lower:
        task = "meander"
    elif "circ" in lower:
        task = "circle"
    else:
        task = fallback_task

    # Trial number (e.g. sp1-H10 -> trial 1, circA-P1 -> trial 1)
    m_trial = re.search(r"(?:sp|mea|circ)(\d+|a|b|c)", lower)
    trial_token = m_trial.group(1) if m_trial else "1"
    trial_num = int(trial_token) if trial_token.isdigit() else (ord(trial_token) - ord("a") + 1)

    # Numeric person index (note: HealthyCircle erroneously uses 'P' prefix inside Healthy zip!)
    m_num = re.search(r"[-_][hp]?(\d+)$", lower)
    if not m_num:
        m_num = re.search(r"(\d+)$", lower)
    pnum = int(m_num.group(1)) if m_num else 0

    group_prefix = "PD" if is_patient else "H"
    subject_id = f"{group_prefix}_{pnum:03d}"
    return subject_id, task, trial_num


def _extract_image_features(img_path: Path) -> Optional[Dict[str, float]]:
    """Extract high-signal motor irregularity features from a static drawing image."""
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None

    h, w = gray.shape
    # Otsu thresholding: ink/stroke pixels are dark against light paper background
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_mask = binary > 0
    total_px = float(h * w)
    ink_px = float(np.sum(ink_mask))
    ink_density = ink_px / max(1.0, total_px)

    # Intensity stats
    gray_norm = gray.astype(np.float64) / 255.0
    ink_vals = gray_norm[ink_mask] if ink_px > 0 else gray_norm.ravel()

    # Skeleton stroke length (downsample slightly if huge for speed & consistency)
    max_dim = max(h, w)
    if max_dim > 512:
        scale = 512.0 / max_dim
        small_bin = cv2.resize(binary, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_NEAREST) > 0
    else:
        small_bin = ink_mask
    skel = skeletonize(small_bin)
    skel_len = float(np.sum(skel))
    skel_norm_len = skel_len / float(max(small_bin.shape))
    stroke_width_est = float(np.sum(small_bin)) / max(1.0, skel_len)

    # Contours & fragmentation
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 10 or len(c) >= 15]
    n_contours = float(len(valid_contours))
    n_small_frags = float(sum(1 for c in contours if 2 <= len(c) < 15))

    # Bounding box & aspect ratio of ink
    ys, xs = np.where(ink_mask)
    if len(xs) >= 10:
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        bbox_w = (x_max - x_min + 1.0) / w
        bbox_h = (y_max - y_min + 1.0) / h
        bbox_area = max(1e-6, bbox_w * bbox_h)
        fill_ratio = ink_density / bbox_area
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        radii = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        diag = float(np.sqrt(h * h + w * w))
        radii_norm = radii / max(1.0, diag)
        r_mean = float(np.mean(radii_norm))
        r_std = float(np.std(radii_norm))
        r_max = float(np.max(radii_norm))
        r_iqr = float(np.percentile(radii_norm, 75) - np.percentile(radii_norm, 25))
    else:
        bbox_w = bbox_h = fill_ratio = r_mean = r_std = r_max = r_iqr = 0.0

    # Radial FFT tremor energy & curvature jitter along skeleton/main contours
    rad_fft_low = rad_fft_mid = rad_fft_high = rad_fft_ratio = 0.0
    curv_mean = curv_std = curv_p95 = 0.0
    if len(valid_contours) > 0:
        main_cnt = max(valid_contours, key=lambda c: len(c)).reshape(-1, 2).astype(np.float64)
        # Subsample contour smoothly to suppress 1-px staircase noise
        stride = max(1, len(main_cnt) // 256)
        pts = main_cnt[::stride]
        if len(pts) >= 16:
            # Radial distance series centered on contour centroid
            c_xy = np.mean(pts, axis=0)
            r_seq = np.linalg.norm(pts - c_xy, axis=1)
            r_seq = r_seq - np.mean(r_seq)
            fft_mag = np.abs(np.fft.rfft(r_seq)) ** 2
            total_e = float(np.sum(fft_mag[1:]) + 1e-8)
            n_bins = max(1, len(fft_mag) - 1)
            b1 = max(2, int(0.15 * n_bins) + 1)
            b2 = max(b1 + 1, int(0.45 * n_bins) + 1)
            rad_fft_low = float(np.sum(fft_mag[1:b1]) / total_e)
            rad_fft_mid = float(np.sum(fft_mag[b1:b2]) / total_e)
            rad_fft_high = float(np.sum(fft_mag[b2:]) / total_e)
            rad_fft_ratio = float((rad_fft_mid + rad_fft_high) / (rad_fft_low + 1e-8))

            # Local turning angles (curvature jitter)
            v1 = pts[1:-1] - pts[:-2]
            v2 = pts[2:] - pts[1:-1]
            n1 = np.linalg.norm(v1, axis=1)
            n2 = np.linalg.norm(v2, axis=1)
            valid = (n1 > 1e-6) & (n2 > 1e-6)
            if np.any(valid):
                cos_ang = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
                cos_ang = np.clip(cos_ang, -1.0, 1.0)
                angles = np.arccos(cos_ang)
                curv_mean = float(np.mean(angles))
                curv_std = float(np.std(angles))
                curv_p95 = float(np.percentile(angles, 95))

    # 7 log-transformed Hu moments
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = [-np.sign(val) * np.log10(abs(val)) if abs(val) > 1e-30 else 0.0 for val in hu]

    # Compact HOG summary stats on standardized 128x128 binary/gray image
    resized = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    hog_vec = hog(
        resized,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    # 9-bin global orientation histogram entropy & spread
    hog_reshaped = hog_vec.reshape(-1, 9)
    orient_mean = np.mean(hog_reshaped, axis=0)
    orient_p = orient_mean / (np.sum(orient_mean) + 1e-8)
    hog_entropy = float(-np.sum(orient_p * np.log2(orient_p + 1e-12)) / np.log2(9))

    # Edge density (Canny)
    edges = cv2.Canny(blur, 50, 150)
    edge_density = float(np.mean(edges > 0))
    edge_to_ink_ratio = edge_density / (ink_density + 1e-6)

    feats: Dict[str, float] = {
        "ink_density": ink_density,
        "ink_gray_mean": float(np.mean(ink_vals)),
        "ink_gray_std": float(np.std(ink_vals)),
        "skel_norm_length": skel_norm_len,
        "stroke_width_est": stroke_width_est,
        "n_contours": n_contours,
        "n_small_fragments": n_small_frags,
        "bbox_width_norm": bbox_w,
        "bbox_height_norm": bbox_h,
        "bbox_fill_ratio": fill_ratio,
        "radial_mean": r_mean,
        "radial_std": r_std,
        "radial_max": r_max,
        "radial_iqr": r_iqr,
        "radial_fft_low": rad_fft_low,
        "radial_fft_mid": rad_fft_mid,
        "radial_fft_high": rad_fft_high,
        "radial_fft_tremor_ratio": rad_fft_ratio,
        "curvature_mean": curv_mean,
        "curvature_std": curv_std,
        "curvature_p95": curv_p95,
        "edge_density": edge_density,
        "edge_to_ink_ratio": edge_to_ink_ratio,
        "hog_mean": float(np.mean(hog_vec)),
        "hog_std": float(np.std(hog_vec)),
        "hog_p90": float(np.percentile(hog_vec, 90)),
        "hog_max": float(np.max(hog_vec)),
        "hog_skew": float(np.mean(((hog_vec - np.mean(hog_vec)) / (np.std(hog_vec) + 1e-8)) ** 3)),
        "hog_orient_entropy": hog_entropy,
        "img_aspect_ratio": float(w) / max(1.0, float(h)),
    }
    for i, hv in enumerate(hu_log):
        feats[f"hu_moment_{i+1}"] = float(hv)
    for b_idx in range(9):
        feats[f"hog_orient_{b_idx}"] = float(orient_mean[b_idx])
    return feats


def _parse_sample_rate(sig_path: Path, default_fs: float = 1000.0) -> float:
    try:
        with open(sig_path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(25):
                line = f.readline()
                if not line or not line.startswith("#"):
                    break
                m = re.search(r"<Samplerate>\s*(\d+(?:\.\d+)?)\s*</Samplerate>", line, flags=re.I)
                if m:
                    return float(m.group(1))
    except Exception:
        pass
    return default_fs


def _extract_signal_features(sig_path: Path) -> Optional[Dict[str, float]]:
    """Extract kinematic & tremor FFT features (vel, acc, jerk, pause ratio) from BiSP 6-ch .txt files."""
    try:
        fs = _parse_sample_rate(sig_path, default_fs=1000.0)
        arr = np.loadtxt(sig_path, comments="#")
        if arr.ndim != 2 or arr.shape[0] < 20 or arr.shape[1] < 2:
            return None
        # Decimate slightly if extremely long (1000 Hz -> 200 Hz) to cut high-freq quantization noise in jerk
        decim = max(1, int(round(fs / 200.0)))
        if arr.shape[0] // decim >= 30:
            arr_d = arr[::decim]
            eff_fs = fs / decim
        else:
            arr_d = arr
            eff_fs = fs
        dt = 1.0 / max(1.0, eff_fs)

        # Composite 3-axis acceleration magnitude (last 3 channels in BiSP smart-pen)
        # Plus per-channel time-series, 1st (vel), 2nd (acc), 3rd (jerk) derivatives & 4-12 Hz tremor FFT
        out: Dict[str, float] = {
            "sig_duration_sec": float(arr.shape[0] / max(1.0, fs)),
            "sig_n_samples": float(arr.shape[0]),
        }

        n_ch = min(arr_d.shape[1], 6)
        # Overall multivariate path length and pause ratio across channels
        diffs = np.diff(arr_d[:, :n_ch], axis=0) / dt
        step_norm = np.linalg.norm(diffs, axis=1)
        acc_vec = np.diff(diffs, axis=0) / dt if len(diffs) >= 2 else np.zeros((1, n_ch))
        jerk_vec = np.diff(acc_vec, axis=0) / dt if len(acc_vec) >= 2 else np.zeros((1, n_ch))
        acc_norm = np.linalg.norm(acc_vec, axis=1)
        jerk_norm = np.linalg.norm(jerk_vec, axis=1)

        out["sig_path_length"] = float(np.sum(np.linalg.norm(np.diff(arr_d[:, :n_ch], axis=0), axis=1)))
        out["sig_vel_mean"] = float(np.mean(step_norm))
        out["sig_vel_std"] = float(np.std(step_norm))
        out["sig_vel_max"] = float(np.max(step_norm))
        out["sig_vel_p95"] = float(np.percentile(step_norm, 95))
        out["sig_acc_mean"] = float(np.mean(acc_norm))
        out["sig_acc_std"] = float(np.std(acc_norm))
        out["sig_acc_p95"] = float(np.percentile(acc_norm, 95))
        out["sig_jerk_mean"] = float(np.mean(jerk_norm))
        out["sig_jerk_std"] = float(np.std(jerk_norm))
        out["sig_jerk_p95"] = float(np.percentile(jerk_norm, 95))
        vel_thr = float(np.percentile(step_norm, 10)) * 1.0 + 1e-6
        out["sig_pause_ratio"] = float(np.mean(step_norm < max(1e-3, 0.05 * float(np.median(step_norm)))))

        # Per-channel summary + 4-12 Hz Parkinsonian tremor energy ratio
        freqs = np.fft.rfftfreq(arr_d.shape[0], d=dt)
        tremor_mask = (freqs >= 4.0) & (freqs <= 12.0)
        vol_mask = (freqs >= 0.5) & (freqs < 4.0)

        for c_idx in range(n_ch):
            col = arr_d[:, c_idx].astype(np.float64)
            c_mean = float(np.mean(col))
            c_std = float(np.std(col))
            c_cent = col - c_mean
            c_iqr = float(np.percentile(col, 75) - np.percentile(col, 25))
            psd = (np.abs(np.fft.rfft(c_cent)) ** 2) / max(1, len(col))
            p_trem = float(np.sum(psd[tremor_mask]))
            p_vol = float(np.sum(psd[vol_mask]))
            ac = psd[freqs > 0]
            dom_f = float(freqs[freqs > 0][int(np.argmax(ac))]) if (len(ac) > 0 and np.sum(ac) > 1e-12) else 0.0
            out[f"sig_ch{c_idx}_mean"] = c_mean
            out[f"sig_ch{c_idx}_std"] = c_std
            out[f"sig_ch{c_idx}_iqr"] = c_iqr
            out[f"sig_ch{c_idx}_dom_freq"] = dom_f
            out[f"sig_ch{c_idx}_tremor_power"] = p_trem
            out[f"sig_ch{c_idx}_tremor_ratio"] = float(p_trem / (p_vol + 1e-8))
        return out
    except Exception:
        return None


def _is_valid_member(path: Path) -> bool:
    s = str(path)
    return "__MACOSX" not in s and not path.name.startswith("._") and path.name != ".DS_Store"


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

    base_url = dataset_cfg.get("unesp_base_url", "https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/")
    archives = dataset_cfg.get("unesp_archives", {})
    file_entries: List[Dict[str, Any]] = []

    image_groups = [
        ("healthy_images", False),
        ("patient_images", True),
    ]
    signal_groups = [
        ("healthy_signals", False),
        ("patient_signals", True),
    ]

    for grp_key, _ in image_groups:
        for rel in archives.get(grp_key, []):
            fname = rel.split("/")[-1]
            entry = download_file(base_url + rel, raw_dir / fname, timeout=240)
            file_entries.append(entry)
            if entry["error"] is not None:
                audit["datasets"][ds_id] = {"status": "download_failed", "files": file_entries}
                raise RuntimeError(f"[{ds_id}] Failed downloading {rel}: {entry['error']}")

    # Include signal zips if already downloaded (or download if configured)
    for grp_key, _ in signal_groups:
        for rel in archives.get(grp_key, []):
            fname = rel.split("/")[-1]
            sig_zip = raw_dir / fname
            if sig_zip.exists() and sig_zip.stat().st_size > 1_000_000:
                entry = download_file(base_url + rel, sig_zip, timeout=240, overwrite=False)
                file_entries.append(entry)

    audit["datasets"][ds_id] = {
        "status": "downloaded",
        "source_mirror": base_url,
        "note_on_github_repo": (
            "emresahinn19/HandPD-NewHandPD-Dataset was verified to be 7.6 GB and unrelated "
            "(vin/train car images), so official UNESP NewHandPD mirror zips were used instead."
        ),
        "files": file_entries,
    }

    extract_dir = raw_dir / "extracted"
    for grp_key, is_patient in image_groups:
        for rel in archives.get(grp_key, []):
            fname = rel.split("/")[-1]
            sub = extract_dir / ("patient" if is_patient else "healthy") / Path(fname).stem
            if not list(sub.rglob("*.jpg")):
                extract_zip(raw_dir / fname, sub)

    # Optionally extract dynamic smart-pen signals if archives are present
    sig_lookup: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    for grp_key, is_patient in signal_groups:
        for rel in archives.get(grp_key, []):
            fname = rel.split("/")[-1]
            szp = raw_dir / fname
            if not (szp.exists() and szp.stat().st_size > 1_000_000):
                continue
            sub = extract_dir / ("patient_sig" if is_patient else "healthy_sig") / Path(fname).stem
            if not list(sub.rglob("*.txt")):
                try:
                    extract_zip(szp, sub)
                except Exception:
                    continue
            for txt_p in sorted(sub.rglob("*.txt")):
                if not _is_valid_member(txt_p):
                    continue
                sid, task, trial = _parse_drawing_identity(txt_p.name, is_patient=is_patient, fallback_task="spiral")
                sf = _extract_signal_features(txt_p)
                if sf is not None:
                    sig_lookup[(sid, task, trial)] = sf

    rows: List[Dict[str, Any]] = []
    for grp_key, is_patient in image_groups:
        for rel in archives.get(grp_key, []):
            fname = rel.split("/")[-1]
            fallback_task = "spiral" if "spiral" in fname.lower() else ("meander" if "meander" in fname.lower() else "circle")
            sub = extract_dir / ("patient" if is_patient else "healthy") / Path(fname).stem
            img_paths = sorted(
                p for p in sub.rglob("*")
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and _is_valid_member(p)
            )
            for p in img_paths:
                sid, task, trial = _parse_drawing_identity(p.name, is_patient=is_patient, fallback_task=fallback_task)
                feats = _extract_image_features(p)
                if feats is None:
                    continue
                row: Dict[str, Any] = {
                    "subject_id": sid,
                    "record_id": f"{sid}_{task}_T{trial}_{p.stem}",
                    "task_is_spiral": 1.0 if task == "spiral" else 0.0,
                    "task_is_meander": 1.0 if task == "meander" else 0.0,
                    "task_is_circle": 1.0 if task == "circle" else 0.0,
                    "target_neuro_abnormality": 1 if is_patient else 0,
                }
                row.update(feats)
                if (sid, task, trial) in sig_lookup:
                    row.update(sig_lookup[(sid, task, trial)])
                rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"[{ds_id}] Extracted 0 valid drawing rows.")

    kinematic_cols = [c for c in df.columns if c.startswith("sig_")]
    static_img_cols = [c for c in df.columns if c not in {"subject_id", "record_id", "target_neuro_abnormality"} and not c.startswith("sig_")]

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
        extra_feature_subsets={
            "static_image_only_features": static_img_cols,
            "dynamic_kinematic_features": kinematic_cols,
        },
        extra_metadata={
            "n_images_processed": int(len(df)),
            "n_signal_files_matched": int(len(sig_lookup)),
            "has_dynamic_kinematics": bool(len(kinematic_cols) > 0),
            "note": "Parkinson's drawing benchmark from official UNESP NewHandPD mirror (not brain tumour labels).",
        },
    )
    audit["datasets"][ds_id]["status"] = "ready"
    audit["datasets"][ds_id]["n_images"] = int(len(df))
    audit["datasets"][ds_id]["n_signals_matched"] = int(len(sig_lookup))
    return stats
