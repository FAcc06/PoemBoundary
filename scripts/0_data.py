#!/usr/bin/env python3
"""
Download EF files by group index CSV and unpack to group folders.

Default layout:
  - input index:  data/volume_index.csv   (columns: htid,group)
  - bz2 cache:    data/volume/            (downloaded .json.bz2, rsync tree)
  - json output:  data/volume_json_by_group/<group>/*.json
  - logs:         data/logs/download_success.csv, data/logs/download_failed.csv

Requirements:
  - rsync installed
  - htid2rsync available (pip install htrc-feature-reader)
"""

from __future__ import annotations

import argparse
import bz2
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd


RSYNC_BASE_DEFAULT = "data.sharc.hathitrust.org::features-2025.04"


def normalize_ark_htid(htid: str) -> str:
    s = htid.strip()
    if ".ark_ " in s:
        prefix, rest = s.split(".ark_ ", 1)
        parts = rest.split()
        if len(parts) >= 2:
            return f"{prefix}.ark:/{parts[0]}/{parts[1]}"
    return s


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def get_rsync_rel_path(htid: str) -> tuple[Optional[str], Optional[str]]:
    code, out, err = run_cmd(["htid2rsync", htid])
    if code != 0 or not out.strip():
        return None, (err.strip() or "htid2rsync failed")
    return out.strip(), None


def download_bz2(rel_path: str, volume_cache_dir: Path, rsync_base: str) -> tuple[Optional[Path], Optional[str]]:
    target_path = volume_cache_dir / rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip existing
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path, None

    src = f"{rsync_base}/{rel_path}"
    code, _, err = run_cmd(["rsync", "-az", "--progress", src, str(target_path)])
    if code != 0:
        return None, (err.strip() or f"rsync failed for {src}")
    if not target_path.exists():
        return None, "rsync returned success but file missing"
    return target_path, None


def unpack_to_group_json(bz2_file: Path, htid: str, group: str, out_root: Path) -> tuple[Optional[Path], Optional[str]]:
    safe_name = htid.replace(":", "+").replace("/", "=") + ".json"
    out_path = out_root / group / safe_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip existing json
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path, None

    try:
        with bz2.open(bz2_file, "rb") as f_in, open(out_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    except Exception as e:  # noqa: BLE001
        return None, f"unpack failed: {e}"
    return out_path, None


def main() -> None:
    ap = argparse.ArgumentParser(description="Download + unpack EF 2.5 by group index CSV.")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--index-csv", type=Path, default=None, help="CSV with columns: htid,group")
    ap.add_argument("--volume-cache-dir", type=Path, default=None, help="where .json.bz2 files are cached")
    ap.add_argument("--out-json-dir", type=Path, default=None, help="output grouped json directory")
    ap.add_argument("--log-dir", type=Path, default=None)
    ap.add_argument("--rsync-base", type=str, default=RSYNC_BASE_DEFAULT)
    ap.add_argument("--limit", type=int, default=None, help="process only first N rows (debug)")
    args = ap.parse_args()

    root = args.project_root.resolve()
    index_csv = args.index_csv or root / "data" / "volume_index.csv"
    volume_cache = args.volume_cache_dir or root / "data" / "volume"
    out_json_root = args.out_json_dir or root / "data" / "volume_json_by_group"
    log_dir = args.log_dir or root / "data" / "logs"
    success_log = log_dir / "download_success.csv"
    failed_log = log_dir / "download_failed.csv"

    if not index_csv.exists():
        raise FileNotFoundError(f"index csv not found: {index_csv}")

    # Check dependencies early
    for bin_name in ("rsync", "htid2rsync"):
        code, _, _ = run_cmd([bin_name, "--help"])
        if code not in (0, 1, 2):  # tools may return non-zero for help, but should execute
            raise RuntimeError(f"{bin_name} not available in PATH")

    volume_cache.mkdir(parents=True, exist_ok=True)
    out_json_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(index_csv)
    if "htid" not in df.columns or "group" not in df.columns:
        raise ValueError("index csv must contain columns: htid,group")
    if args.limit:
        df = df.head(args.limit)

    total = len(df)
    ok = 0
    fail = 0

    with open(success_log, "w", newline="", encoding="utf-8") as fs, open(
        failed_log, "w", newline="", encoding="utf-8"
    ) as ff:
        ws = csv.writer(fs)
        wf = csv.writer(ff)
        ws.writerow(["htid", "group", "normalized_htid", "rsync_rel_path", "bz2_path", "json_path"])
        wf.writerow(["htid", "group", "stage", "error"])

        for i, row in df.iterrows():
            htid = str(row["htid"]).strip()
            group = str(row["group"]).strip()
            norm = normalize_ark_htid(htid)
            prefix = f"[{i+1}/{total}] {htid} ({group})"

            rel_path, err = get_rsync_rel_path(norm)
            if err:
                fail += 1
                wf.writerow([htid, group, "htid2rsync", err])
                print(f"{prefix} -> FAIL htid2rsync: {err}")
                continue

            bz2_path, err = download_bz2(rel_path, volume_cache, args.rsync_base)
            if err or bz2_path is None:
                fail += 1
                wf.writerow([htid, group, "rsync_download", err or "unknown download error"])
                print(f"{prefix} -> FAIL download: {err}")
                continue

            json_path, err = unpack_to_group_json(bz2_path, htid, group, out_json_root)
            if err or json_path is None:
                fail += 1
                wf.writerow([htid, group, "unpack", err or "unknown unpack error"])
                print(f"{prefix} -> FAIL unpack: {err}")
                continue

            ok += 1
            ws.writerow([htid, group, norm, rel_path, str(bz2_path), str(json_path)])
            print(f"{prefix} -> OK")

    summary = {
        "total": total,
        "success": ok,
        "failed": fail,
        "index_csv": str(index_csv),
        "volume_cache_dir": str(volume_cache),
        "out_json_dir": str(out_json_root),
        "success_log": str(success_log),
        "failed_log": str(failed_log),
        "rsync_base": args.rsync_base,
    }
    summary_path = log_dir / "download_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

