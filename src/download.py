"""Download helper with SHA-256 hashing, streaming writes, and audit logging."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


DEFAULT_HEADERS = {
    "User-Agent": "top5-brain-tumour-pipeline/1.0 (scientific-research; python-requests)"
}


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a local file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest_path: Path,
    timeout: int = 120,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Stream a remote file to disk and return an audit entry dict."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    entry: Dict[str, Any] = {
        "url": url,
        "local_path": str(dest_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "http_status": None,
        "size_bytes": None,
        "sha256": None,
        "cached": False,
        "error": None,
    }

    if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
        entry["http_status"] = 200
        entry["size_bytes"] = dest_path.stat().st_size
        entry["sha256"] = compute_sha256(dest_path)
        entry["cached"] = True
        return entry

    try:
        with requests.get(url, headers=DEFAULT_HEADERS, stream=True, timeout=timeout, allow_redirects=True) as r:
            entry["http_status"] = r.status_code
            entry["final_url"] = r.url
            r.raise_for_status()
            tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            tmp_path.replace(dest_path)
        entry["size_bytes"] = dest_path.stat().st_size
        entry["sha256"] = compute_sha256(dest_path)
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def fetch_json(url: str, timeout: int = 30) -> Tuple[Optional[Dict[str, Any]], int, Optional[str]]:
    """Fetch JSON from an API endpoint and return (data, http_status, error)."""
    try:
        r = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout, allow_redirects=True)
        status = r.status_code
        r.raise_for_status()
        return r.json(), status, None
    except Exception as exc:
        status = exc.response.status_code if getattr(exc, "response", None) is not None else 0
        return None, status, f"{type(exc).__name__}: {exc}"


def extract_zip(zip_path: Path, extract_dir: Path) -> List[str]:
    """Extract a ZIP archive safely (preventing path traversal)."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[str] = []
    target_root = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (extract_dir / member.filename).resolve()
            if not str(dest).startswith(str(target_root)):
                raise RuntimeError(f"Unsafe zip member path blocked: {member.filename}")
            zf.extract(member, extract_dir)
            extracted.append(member.filename)
    return extracted


def save_audit(audit: Dict[str, Any], audit_path: Path) -> None:
    """Persist download_audit.json cleanly."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
