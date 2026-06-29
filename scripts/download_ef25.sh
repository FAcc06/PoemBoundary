#!/usr/bin/env bash
set -euo pipefail

# Project root = parent of scripts/
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LIST_FILE="${ROOT_DIR}/data/list.txt"
OUT_DIR="${ROOT_DIR}/data/volume"
TMP_DIR="${ROOT_DIR}/data/.tmp_rsync"
NORM_LIST="${TMP_DIR}/htids_normalized.txt"
RSYNC_PATHS="${TMP_DIR}/rsync_paths.txt"
FAILED_LIST="${TMP_DIR}/htids_failed.txt"

# EF 2.5 rsync endpoint
RSYNC_BASE="data.sharc.hathitrust.org::features-2025.04"

mkdir -p "${OUT_DIR}" "${TMP_DIR}"

if [[ ! -f "${LIST_FILE}" ]]; then
  echo "ERROR: list file not found: ${LIST_FILE}"
  exit 1
fi

# 0) check dependency
if ! command -v htid2rsync >/dev/null 2>&1; then
  echo "ERROR: htid2rsync not found."
  echo "Install it first: pip install htrc-feature-reader"
  exit 1
fi

echo "[1/4] Normalize HTIDs from list.txt ..."
python3 - <<'PY' "${LIST_FILE}" "${NORM_LIST}"
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

def normalize(htid: str) -> str:
    # Example: dul1.ark_ 13960 s2st3fdcwc7 -> dul1.ark:/13960/s2st3fdcwc7
    s = htid.strip()
    if ".ark_ " in s:
        prefix, rest = s.split(".ark_ ", 1)
        parts = rest.split()
        if len(parts) >= 2:
            return f"{prefix}.ark:/{parts[0]}/{parts[1]}"
    return s

lines = [normalize(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"normalized {len(lines)} ids -> {dst}")
PY

echo "[2/4] Build rsync relative paths ..."
: > "${RSYNC_PATHS}"
: > "${FAILED_LIST}"

while IFS= read -r htid; do
  if out="$(htid2rsync "${htid}" 2>/dev/null)"; then
    echo "${out}" >> "${RSYNC_PATHS}"
  else
    echo "${htid}" >> "${FAILED_LIST}"
  fi
done < "${NORM_LIST}"

ok_count="$(wc -l < "${RSYNC_PATHS}" | tr -d ' ')"
fail_count="$(wc -l < "${FAILED_LIST}" | tr -d ' ')"
echo "  rsync paths: ${ok_count}"
echo "  failed ids : ${fail_count}"

if [[ "${ok_count}" -eq 0 ]]; then
  echo "ERROR: no valid rsync paths generated."
  exit 1
fi

echo "[3/4] Download EF 2.5 files with rsync ..."
# -a archive, -z compress, -v verbose
# --relative keeps directory tree from rsync paths
rsync -azv --progress \
  --files-from="${RSYNC_PATHS}" \
  "${RSYNC_BASE}/" \
  "${OUT_DIR}/"

echo "[4/4] Done."
echo "Downloaded files under: ${OUT_DIR}"
echo "Path list: ${RSYNC_PATHS}"
echo "Failed IDs: ${FAILED_LIST}"