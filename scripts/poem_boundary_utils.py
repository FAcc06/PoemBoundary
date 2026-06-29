"""Shared helpers for poem-boundary SFT pipeline."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

VALID_LABELS: tuple[str, ...] = ("single", "start", "middle", "end", "other")
INVALID_LABEL = "invalid"

LONG_TO_SHORT: dict[str, str] = {
    "single_page_poem": "single",
    "start_of_poem": "start",
    "middle_of_poem": "middle",
    "end_of_poem": "end",
    "other_page": "other",
}

SHORT_TO_LONG: dict[str, str] = {v: k for k, v in LONG_TO_SHORT.items()}

VARIANT_DIRS: dict[str, str] = {
    "v1": "5class_v1_token",
    "v1_token": "5class_v1_token",
    "v2": "5class_v2_combined",
    "v2_combined": "5class_v2_combined",
    "v3": "5class_v3_numeric",
    "v3_numeric": "5class_v3_numeric",
}

DEFAULT_PROMPT_BY_VARIANT: dict[str, str] = {
    "v1": "prompts/poem_boundary_v1.txt",
    "v1_token": "prompts/poem_boundary_v1.txt",
    "v2": "prompts/poem_boundary_v2.txt",
    "v2_combined": "prompts/poem_boundary_v2.txt",
    "v3": "prompts/poem_boundary_v3.txt",
    "v3_numeric": "prompts/poem_boundary_v3.txt",
}

SPLIT_NAMES = ("train", "validation", "test")


def normalize_label(label: str) -> str:
    s = label.strip().lower()
    if s in VALID_LABELS:
        return s
    if s in LONG_TO_SHORT:
        return LONG_TO_SHORT[s]
    raise ValueError(f"Unknown label: {label!r}")


def make_page_id(htid: str, page_seq: int) -> str:
    safe_htid = re.sub(r"\s+", "_", htid.strip())
    return f"{safe_htid}__p{int(page_seq):05d}"


def load_prompt(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return text


def resolve_prompt_path(project_root: Path, variant: str, prompt_path: Path | None) -> Path:
    if prompt_path is not None:
        return prompt_path if prompt_path.is_absolute() else project_root / prompt_path
    key = variant if variant in DEFAULT_PROMPT_BY_VARIANT else "v1_token"
    rel = DEFAULT_PROMPT_BY_VARIANT[key]
    path = project_root / rel
    if not path.exists():
        raise FileNotFoundError(f"Default prompt not found for variant={variant}: {path}")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def feature_heading_for_variant(variant: str) -> str:
    if variant.startswith("v3"):
        return "Numeric features:"
    if variant.startswith("v2"):
        return "Page features:"
    return "Token frequencies:"


def resolve_feature_dir(project_root: Path, variant: str, feature_dir: Path | None) -> Path:
    if feature_dir is not None:
        path = feature_dir if feature_dir.is_absolute() else project_root / feature_dir
    else:
        key = variant if variant in VARIANT_DIRS else "v1_token"
        path = project_root / "data" / VARIANT_DIRS[key]
    if not path.exists():
        raise FileNotFoundError(f"Feature directory not found: {path}")
    return path


def build_volume_index(rows: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    index: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        index[row["htid"]][int(row["page_seq"])] = row
    return index


def load_volume_index(feature_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """Load train+validation+test to resolve neighbor page features."""
    all_rows: list[dict[str, Any]] = []
    for split in SPLIT_NAMES:
        path = feature_dir / f"{split}.jsonl"
        if path.exists():
            all_rows.extend(load_jsonl(path))
    if not all_rows:
        raise FileNotFoundError(f"No split jsonl found under {feature_dir}")
    return build_volume_index(all_rows)


def neighbor_text(
    volume: dict[int, dict[str, Any]],
    page_seq: int,
    offset: int,
    empty_marker: str,
) -> tuple[int | None, str]:
    target = page_seq + offset
    rec = volume.get(target)
    if rec is None:
        return None, empty_marker
    text = str(rec.get("input_text") or "").strip()
    return target, text or "[EMPTY]"


def format_user_input(
    row: dict[str, Any],
    volume: dict[int, dict[str, Any]],
    *,
    context_window: int = 1,
    feature_heading: str = "Token frequencies:",
    no_prev_marker: str = "[NO_PREV_PAGE]",
    no_next_marker: str = "[NO_NEXT_PAGE]",
) -> str:
    htid = row["htid"]
    page_seq = int(row["page_seq"])
    page_id = make_page_id(htid, page_seq)
    current_text = str(row.get("input_text") or "").strip()

    parts = [
        f"Page ID: {page_id}",
        f"HTID: {htid}",
        f"Page sequence: {page_seq}",
        "",
    ]

    if context_window > 0:
        for offset in range(-context_window, 0):
            seq, text = neighbor_text(volume, page_seq, offset, no_prev_marker)
            if seq is None:
                parts.extend(["--- Previous context ---", no_prev_marker, ""])
            else:
                parts.extend([f"--- Previous page (seq {seq}) ---", text, ""])

    parts.extend(
        [
            f"--- Current page (seq {page_seq}) ---",
            feature_heading,
            current_text or "[EMPTY]",
        ]
    )

    if context_window > 0:
        parts.append("")
        for offset in range(1, context_window + 1):
            seq, text = neighbor_text(volume, page_seq, offset, no_next_marker)
            if seq is None:
                parts.extend(["--- Next context ---", no_next_marker, ""])
            else:
                parts.extend([f"--- Next page (seq {seq}) ---", text, ""])

    return "\n".join(parts).strip()


def row_to_messages(
    row: dict[str, Any],
    instruction: str,
    volume_index: dict[str, dict[int, dict[str, Any]]],
    *,
    context_window: int,
    feature_heading: str,
) -> dict[str, list[dict[str, str]]]:
    user_input = format_user_input(
        row,
        volume_index[row["htid"]],
        context_window=context_window,
        feature_heading=feature_heading,
    )
    return {
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": normalize_label(str(row["label"]))},
        ]
    }


def parse_predicted_label(raw_output: str) -> str:
    text = raw_output.strip().lower()
    if not text:
        return INVALID_LABEL

    first_line = text.splitlines()[0].strip(" .\"'`")
    if first_line in VALID_LABELS:
        return first_line

    for long_name, short_name in LONG_TO_SHORT.items():
        if long_name in text:
            return short_name

    found: list[str] = []
    for label in VALID_LABELS:
        if re.search(rf"\b{re.escape(label)}\b", text):
            found.append(label)
    if found:
        return found[-1]
    return INVALID_LABEL
