#!/usr/bin/env python3
"""
Build 5-class page-level datasets from EF + boundary annotations.

Labels:
  - single_page_poem
  - start_of_poem
  - middle_of_poem
  - end_of_poem
  - other_page

Outputs (under data/):
  5class_master/      train.jsonl, validation.jsonl, test.jsonl
  5class_v1_token/    train.jsonl, validation.jsonl, test.jsonl
  5class_v2_combined/ train.jsonl, validation.jsonl, test.jsonl
  5class_v3_numeric/  train.jsonl, validation.jsonl, test.jsonl
  page_dataset_5class_stats.json
"""

from __future__ import annotations

import argparse
import bz2
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


LABELS = [
    "single_page_poem",
    "start_of_poem",
    "middle_of_poem",
    "end_of_poem",
    "other_page",
]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# Volumes with ~95%+ other_page pages; skew test split label distribution.
DEFAULT_EXCLUDE_HTIDS = (
    "emu.010001297436",
    "mdp.39015011340133",
)


def normalize_ark_htid(htid: str) -> str:
    s = htid.strip()
    if ".ark_ " in s:
        prefix, rest = s.split(".ark_ ", 1)
        parts = rest.split()
        if len(parts) >= 2:
            return f"{prefix}.ark:/{parts[0]}/{parts[1]}"
    return s


def htid_to_filename(htid: str) -> str:
    return htid.replace(":", "+").replace("/", "=") + ".json.bz2"


def find_ef_bz2(volume_dir: Path, raw_htid: str, norm_htid: str) -> Path | None:
    names = [htid_to_filename(raw_htid), htid_to_filename(norm_htid)]
    for n in names:
        p = volume_dir / n
        if p.exists():
            return p
    for n in names:
        hits = list(volume_dir.rglob(n))
        if hits:
            return hits[0]
    return None


def load_ranges(boundary_dir: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for csv_path in sorted(boundary_dir.rglob("*.csv")):
        htid = csv_path.stem
        region = csv_path.parent.name
        df = pd.read_csv(csv_path)
        df["Htrc_page_start"] = pd.to_numeric(df["Htrc_page_start"], errors="coerce")
        df["Htrc_page_end"] = pd.to_numeric(df["Htrc_page_end"], errors="coerce")
        df = df.dropna(subset=["Htrc_page_start", "Htrc_page_end"])
        spans: list[dict[str, Any]] = []
        for i, row in df.iterrows():
            s = int(row["Htrc_page_start"])
            e = int(row["Htrc_page_end"])
            if e < s:
                continue
            spans.append(
                {
                    "start": s,
                    "end": e,
                    "len": e - s + 1,
                    "region": region,
                    "title": str(row.get("Title", "")),
                    "poem_id": f"{htid}__p{s}_{e}__{i}",
                }
            )
        out[htid] = spans
    return out


def page_seq_to_int(page: dict[str, Any]) -> int | None:
    seq = page.get("seq")
    if seq is None:
        return None
    try:
        return int(seq)
    except (TypeError, ValueError):
        return None


def aggregate_token_counts(page: dict[str, Any]) -> Counter:
    c: Counter = Counter()
    for part_key in ("header", "body", "footer"):
        part = page.get(part_key)
        if not isinstance(part, dict):
            continue
        tpc = part.get("tokenPosCount") or {}
        if not isinstance(tpc, dict):
            continue
        for token, pos_counts in tpc.items():
            if isinstance(pos_counts, dict):
                c[token] += sum(int(v) for v in pos_counts.values() if v is not None)
            else:
                try:
                    c[token] += int(pos_counts)
                except (TypeError, ValueError):
                    pass
    return c


def aggregate_begin_char(page: dict[str, Any]) -> Counter:
    c: Counter = Counter()
    for part_key in ("header", "body", "footer"):
        part = page.get(part_key)
        if not isinstance(part, dict):
            continue
        bcc = part.get("beginCharCount") or {}
        if not isinstance(bcc, dict):
            continue
        for ch, cnt in bcc.items():
            try:
                c[ch] += int(cnt)
            except (TypeError, ValueError):
                pass
    return c


def find_span(page_seq: int, spans: list[dict[str, Any]]) -> dict[str, Any] | None:
    for sp in spans:
        if sp["start"] <= page_seq <= sp["end"]:
            return sp
    return None


def assign_label(page_seq: int, span: dict[str, Any] | None) -> str:
    if span is None:
        return "other_page"
    s, e = span["start"], span["end"]
    if s == e == page_seq:
        return "single_page_poem"
    if page_seq == s:
        return "start_of_poem"
    if page_seq == e:
        return "end_of_poem"
    return "middle_of_poem"


def make_token_text(token_counts: Counter, top_k: int) -> str:
    if not token_counts:
        return "[EMPTY]"
    return "\n".join(f"{tok}: {cnt}" for tok, cnt in token_counts.most_common(top_k))


def make_numeric_fields(page: dict[str, Any], begin_char: Counter) -> dict[str, float | int]:
    token_count = int(page.get("tokenCount") or 0)
    line_count = int(page.get("lineCount") or 0)
    empty_line_count = int(page.get("emptyLineCount") or 0)

    total = sum(begin_char.values())
    upper = sum(v for k, v in begin_char.items() if k.isupper())
    lower = sum(v for k, v in begin_char.items() if k.islower())
    nonalpha = sum(v for k, v in begin_char.items() if not k.isalpha())

    def safe_ratio(n: int, d: int) -> float:
        return float(n) / d if d > 0 else 0.0

    return {
        "token_count": token_count,
        "line_count": line_count,
        "empty_line_count": empty_line_count,
        "uppercase_blc_count": upper,
        "lowercase_blc_count": lower,
        "nonalpha_blc_count": nonalpha,
        "uppercase_blc_ratio": round(safe_ratio(upper, total), 4),
        "lowercase_blc_ratio": round(safe_ratio(lower, total), 4),
        "nonalpha_blc_ratio": round(safe_ratio(nonalpha, total), 4),
    }


def make_numeric_text(n: dict[str, Any]) -> str:
    keys = [
        "token_count",
        "line_count",
        "empty_line_count",
        "uppercase_blc_count",
        "lowercase_blc_count",
        "nonalpha_blc_count",
        "uppercase_blc_ratio",
        "lowercase_blc_ratio",
        "nonalpha_blc_ratio",
    ]
    return "\n".join(f"{k}: {n[k]}" for k in keys)


def split_htids(
    htids: list[str], seed: int, train_frac: float, val_frac: float
) -> dict[str, str]:
    random.Random(seed).shuffle(htids)
    n = len(htids)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    mapping: dict[str, str] = {}
    for i, h in enumerate(htids):
        if i < n_train:
            mapping[h] = "train"
        elif i < n_train + n_val:
            mapping[h] = "validation"
        else:
            mapping[h] = "test"
    return mapping


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_split_files(
    out_root: Path,
    df: pd.DataFrame,
    *,
    columns: list[str] | None = None,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        sub = df[df["split"] == split]
        if columns is not None:
            sub = sub[columns]
        path = out_root / f"{split}.jsonl"
        write_jsonl(path, sub.to_dict(orient="records"))
        paths[split] = str(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 5-class datasets.")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--index-csv", type=Path, default=None)
    ap.add_argument("--boundary-dir", type=Path, default=None)
    ap.add_argument("--volume-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument(
        "--exclude-htids",
        nargs="*",
        default=list(DEFAULT_EXCLUDE_HTIDS),
        help="HTIDs to omit (default: high-other_page outlier volumes)",
    )
    ap.add_argument(
        "--include-all-volumes",
        action="store_true",
        help="Do not exclude any HTIDs (overrides --exclude-htids)",
    )
    args = ap.parse_args()

    root = args.project_root.resolve()
    index_csv = args.index_csv or root / "data" / "volume_index.csv"
    boundary_dir = args.boundary_dir or (
        root / "data" / "boundary" if (root / "data" / "boundary").exists() else root / "boundary"
    )
    volume_dir = args.volume_dir or (
        root / "data" / "volume" if (root / "data" / "volume").exists() else root / "ef25_data"
    )
    out_dir = args.out_dir or root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not index_csv.exists():
        raise FileNotFoundError(f"index csv not found: {index_csv}")

    idx_df = pd.read_csv(index_csv)
    if "htid" not in idx_df.columns or "group" not in idx_df.columns:
        raise ValueError("volume_index.csv must include columns: htid,group")

    spans_by_htid = load_ranges(boundary_dir)

    exclude_htids: set[str] = set()
    if not args.include_all_volumes:
        exclude_htids = {h.strip() for h in args.exclude_htids if h.strip()}

    records: list[dict[str, Any]] = []
    skipped_no_ef = 0
    skipped_no_boundary = 0
    skipped_excluded = 0

    for _, row in idx_df.iterrows():
        raw_htid = str(row["htid"]).strip()
        if raw_htid in exclude_htids:
            skipped_excluded += 1
            continue
        group = str(row["group"]).strip()
        norm_htid = normalize_ark_htid(raw_htid)
        spans = spans_by_htid.get(raw_htid)
        if spans is None:
            skipped_no_boundary += 1
            continue

        ef_path = find_ef_bz2(volume_dir, raw_htid, norm_htid)
        if ef_path is None:
            skipped_no_ef += 1
            continue

        with bz2.open(ef_path, "rt", encoding="utf-8") as f:
            ef = json.load(f)
        pages = (ef.get("features") or {}).get("pages") or []

        for p in pages:
            page_seq = page_seq_to_int(p)
            if page_seq is None:
                continue
            span = find_span(page_seq, spans)
            label = assign_label(page_seq, span)
            label_id = LABEL2ID[label]

            token_counts = aggregate_token_counts(p)
            begin_chars = aggregate_begin_char(p)
            numeric = make_numeric_fields(p, begin_chars)

            token_text = make_token_text(token_counts, args.top_k)
            numeric_text = make_numeric_text(numeric)
            combined_text = f"Numeric features:\n{numeric_text}\n\nToken frequencies:\n{token_text}"

            rec = {
                "htid": raw_htid,
                "htid_normalized": norm_htid,
                "group": group,
                "page_seq": page_seq,
                "label": label,
                "label_id": label_id,
                "poem_id": span["poem_id"] if span else None,
                "poem_title": span["title"] if span else None,
                "poem_start": span["start"] if span else None,
                "poem_end": span["end"] if span else None,
                "poem_length": span["len"] if span else 0,
                **numeric,
                "token_frequency": dict(token_counts.most_common(args.top_k)),
                "token_frequency_text": token_text,
                "numeric_feature_text": numeric_text,
                "combined_feature_text": combined_text,
            }
            records.append(rec)

    if not records:
        raise RuntimeError("No records generated.")

    df = pd.DataFrame(records)
    htid_split = split_htids(
        htids=df["htid"].drop_duplicates().tolist(),
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )
    df["split"] = df["htid"].map(htid_split)

    variant_cols = ["htid", "page_seq", "label", "label_id"]

    master_paths = write_split_files(out_dir / "5class_master", df)
    v1_paths = write_split_files(
        out_dir / "5class_v1_token",
        df.assign(input_text=df["token_frequency_text"]),
        columns=[*variant_cols, "input_text"],
    )
    v2_paths = write_split_files(
        out_dir / "5class_v2_combined",
        df.assign(input_text=df["combined_feature_text"]),
        columns=[*variant_cols, "input_text"],
    )
    v3_paths = write_split_files(
        out_dir / "5class_v3_numeric",
        df.assign(input_text=df["numeric_feature_text"]),
        columns=[*variant_cols, "input_text"],
    )

    # Transition check
    invalid_transitions = defaultdict(int)
    valid_next = {
        "other_page": {"other_page", "single_page_poem", "start_of_poem"},
        "single_page_poem": {"other_page", "single_page_poem", "start_of_poem"},
        "start_of_poem": {"middle_of_poem", "end_of_poem"},
        "middle_of_poem": {"middle_of_poem", "end_of_poem"},
        "end_of_poem": {"other_page", "single_page_poem", "start_of_poem"},
    }
    for htid, sub in df.sort_values(["htid", "page_seq"]).groupby("htid"):
        labels = sub["label"].tolist()
        for a, b in zip(labels[:-1], labels[1:]):
            if b not in valid_next[a]:
                invalid_transitions[f"{a}->{b}"] += 1

    stats = {
        "inputs": {
            "index_csv": str(index_csv),
            "boundary_dir": str(boundary_dir),
            "volume_dir": str(volume_dir),
            "seed": args.seed,
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "top_k": args.top_k,
            "exclude_htids": sorted(exclude_htids),
        },
        "summary": {
            "records_written": int(len(df)),
            "volumes": int(df["htid"].nunique()),
            "skipped_no_ef": int(skipped_no_ef),
            "skipped_no_boundary": int(skipped_no_boundary),
            "skipped_excluded": int(skipped_excluded),
        },
        "label_counts": df["label"].value_counts().to_dict(),
        "label_counts_by_split": {
            split: df[df["split"] == split]["label"].value_counts().to_dict()
            for split in ("train", "validation", "test")
        },
        "split_counts_pages": df["split"].value_counts().to_dict(),
        "split_counts_volumes": df.drop_duplicates("htid")["split"].value_counts().to_dict(),
        "invalid_transitions": dict(sorted(invalid_transitions.items())),
        "outputs": {
            "master": master_paths,
            "v1_token": v1_paths,
            "v2_combined": v2_paths,
            "v3_numeric": v3_paths,
        },
    }
    stats_path = out_dir / "page_dataset_5class_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote master: {out_dir / '5class_master'}")
    print(f"Wrote v1: {out_dir / '5class_v1_token'}")
    print(f"Wrote v2: {out_dir / '5class_v2_combined'}")
    print(f"Wrote v3: {out_dir / '5class_v3_numeric'}")
    print(f"Wrote stats: {stats_path}")
    print("Split pages:", stats["split_counts_pages"])
    print("Split volumes:", stats["split_counts_volumes"])
    print("Label counts:", stats["label_counts"])


if __name__ == "__main__":
    main()

