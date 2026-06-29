#!/usr/bin/env python3
"""Evaluate base or LoRA SFT model on poem-boundary test/validation set.

Reads existing 5class feature JSONL, loads prompt from file,
and builds page context at runtime (same as train_sft.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from poem_boundary_utils import (  # noqa: E402
    INVALID_LABEL,
    VALID_LABELS,
    feature_heading_for_variant,
    format_user_input,
    load_jsonl,
    load_prompt,
    load_volume_index,
    make_page_id,
    normalize_label,
    parse_predicted_label,
    resolve_feature_dir,
    resolve_prompt_path,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate poem-boundary SFT model.")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter_path", type=Path, default=None, help="LoRA adapter dir; omit for base model")
    ap.add_argument("--prompt_path", type=Path, default=None, help="Default: prompts/poem_boundary_v{1,2,3}.txt by variant")
    ap.add_argument("--variant", default="v1_token", choices=["v1_token", "v2_combined", "v3_numeric"])
    ap.add_argument("--feature_dir", type=Path, default=None)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--context_window", type=int, default=1)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--use_4bit", action="store_true")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--bf16", action="store_true", default=True)
    return ap.parse_args()


def build_chat_prompt(tokenizer, instruction: str, user_input: str) -> str:
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


@torch.inference_mode()
def generate_label(model, tokenizer, instruction: str, user_input: str, max_new_tokens: int) -> str:
    prompt = build_chat_prompt(tokenizer, instruction, user_input)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, enc["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def plot_confusion_matrix(cm, labels, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skip confusion_matrix.png")
        return
    
    # Calculate row percentages (normalize by row)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(9, 7))
    # Color by row percentages instead of raw counts
    im = ax.imshow(cm_percent, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=100)
    ax.figure.colorbar(im, ax=ax, label="Row Percentage (%)")
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Gold",
        xlabel="Predicted",
        title="Confusion matrix (colored by row percentage)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Display both count and percentage in each cell
    thresh = 50  # Use 50% as threshold for text color
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            percent = cm_percent[i, j]
            text = f"{count}\n({percent:.1f}%)"
            ax.text(
                j, i, text,
                ha="center", va="center",
                color="white" if percent > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project_root = Path(".").resolve()
    prompt_path = resolve_prompt_path(project_root, args.variant, args.prompt_path)
    feature_dir = resolve_feature_dir(project_root, args.variant, args.feature_dir)
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_path = feature_dir / f"{args.split}.jsonl"
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing split file: {eval_path}")

    instruction = load_prompt(prompt_path)
    feature_heading = feature_heading_for_variant(args.variant)
    volume_index = load_volume_index(feature_dir)
    rows = load_jsonl(eval_path)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    model_kwargs: dict = {"trust_remote_code": True}
    if args.use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = torch.bfloat16 if args.bf16 else torch.float32
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    if args.adapter_path is not None:
        adapter_path = args.adapter_path if args.adapter_path.is_absolute() else project_root / args.adapter_path
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    records = []
    for row in tqdm(rows, desc="eval"):
        user_input = format_user_input(
            row,
            volume_index[row["htid"]],
            context_window=args.context_window,
            feature_heading=feature_heading,
        )
        raw = generate_label(model, tokenizer, instruction, user_input, args.max_new_tokens)
        gold = normalize_label(str(row["label"]))
        pred = parse_predicted_label(raw)
        records.append(
            {
                "id": make_page_id(row["htid"], int(row["page_seq"])),
                "htid": row["htid"],
                "page_seq": row["page_seq"],
                "gold_label": gold,
                "pred_label": pred,
                "raw_output": raw,
                "correct": gold == pred,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "predictions.csv", index=False)

    invalid_count = int((df["pred_label"] == INVALID_LABEL).sum())
    eval_labels = list(VALID_LABELS)
    y_true = df["gold_label"].tolist()
    y_pred = df["pred_label"].tolist()

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=eval_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=eval_labels, average="weighted", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=eval_labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    report = classification_report(y_true, y_pred, labels=eval_labels, zero_division=0, output_dict=True)

    results = {
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "feature_dir": str(feature_dir),
        "split": args.split,
        "context_window": args.context_window,
        "prompt_path": str(prompt_path),
        "num_samples": len(df),
        "invalid_output_count": invalid_count,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(eval_labels)
        },
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": eval_labels,
    }
    (output_dir / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_confusion_matrix(cm, eval_labels, output_dir / "confusion_matrix.png")

    print(f"Split: {args.split} from {feature_dir}")
    print(f"Context window: {args.context_window}")
    print(f"Samples: {len(df)} | Invalid: {invalid_count}")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
    print(f"Saved -> {output_dir}")


if __name__ == "__main__":
    main()
