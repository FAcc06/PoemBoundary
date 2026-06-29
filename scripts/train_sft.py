#!/usr/bin/env python3
"""LoRA/QLoRA SFT for poem-boundary classification.

Reads existing 5class feature JSONL directly, loads prompt from file,
and builds page context at runtime (no separate SFT build step).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from poem_boundary_utils import (  # noqa: E402
    feature_heading_for_variant,
    load_prompt,
    load_volume_index,
    resolve_feature_dir,
    resolve_prompt_path,
    row_to_messages,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train LoRA SFT for poem boundary labels.")
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompt_path", type=Path, default=None, help="Default: prompts/poem_boundary_v{1,2,3}.txt by variant")
    ap.add_argument("--variant", default="v1_token", choices=["v1_token", "v2_combined", "v3_numeric"])
    ap.add_argument("--feature_dir", type=Path, default=None, help="Default: data/5class_{variant}")
    ap.add_argument("--context_window", type=int, default=1, help="Neighbor pages per side (0 = none)")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--num_train_epochs", type=float, default=3.0)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--max_seq_length", type=int, default=2048)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--logging_steps", type=int, default=25)
    ap.add_argument("--save_strategy", default="epoch", choices=["no", "epoch", "steps"])
    ap.add_argument("--eval_strategy", default="epoch", choices=["no", "epoch", "steps"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_4bit", action="store_true", help="Enable QLoRA")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--gradient_checkpointing", action="store_true", default=True)
    ap.add_argument("--no_gradient_checkpointing", action="store_true")
    return ap.parse_args()


def load_split_as_messages(
    feature_dir: Path,
    split: str,
    instruction: str,
    volume_index: dict,
    context_window: int,
    feature_heading: str,
) -> Dataset | None:
    path = feature_dir / f"{split}.jsonl"
    if not path.exists():
        return None
    raw = load_dataset("json", data_files=str(path), split="train")

    def _map(row):
        return row_to_messages(
            row,
            instruction,
            volume_index,
            context_window=context_window,
            feature_heading=feature_heading,
        )

    return raw.map(_map, remove_columns=raw.column_names)


def main() -> None:
    args = parse_args()
    project_root = Path(".").resolve()
    prompt_path = resolve_prompt_path(project_root, args.variant, args.prompt_path)
    feature_dir = resolve_feature_dir(project_root, args.variant, args.feature_dir)
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    instruction = load_prompt(prompt_path)
    feature_heading = feature_heading_for_variant(args.variant)
    volume_index = load_volume_index(feature_dir)

    train_ds = load_split_as_messages(
        feature_dir, "train", instruction, volume_index, args.context_window, feature_heading
    )
    if train_ds is None:
        raise FileNotFoundError(f"Missing train.jsonl in {feature_dir}")
    eval_ds = load_split_as_messages(
        feature_dir, "validation", instruction, volume_index, args.context_window, feature_heading
    )

    use_bf16 = args.bf16 and not args.no_bf16 and not args.use_4bit
    use_gc = args.gradient_checkpointing and not args.no_gradient_checkpointing

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    model_kwargs: dict = {"trust_remote_code": True}
    if args.use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = {"": local_rank}
    else:
        model_kwargs["dtype"] = torch.bfloat16 if use_bf16 else torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    if not args.use_4bit and torch.cuda.is_available():
        model = model.to(local_rank)
    if use_gc:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy=args.eval_strategy if eval_ds is not None else "no",
        save_strategy=args.save_strategy,
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="eval_loss" if eval_ds is not None else None,
        greater_is_better=False,
        max_length=args.max_seq_length,
        packing=False,
        assistant_only_loss=True,
        bf16=use_bf16,
        fp16=not use_bf16 and not args.use_4bit,
        gradient_checkpointing=use_gc,
        report_to="none",
        seed=args.seed,
        save_total_limit=2,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    trainer.save_model(str(output_dir / "adapter_model"))
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))

    (output_dir / "metrics.json").write_text(
        json.dumps(train_result.metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "training_args.json").write_text(
        json.dumps(trainer.args.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "train_config.json").write_text(
        json.dumps(
            {
                "model_name_or_path": args.model_name_or_path,
                "prompt_path": str(prompt_path),
                "feature_dir": str(feature_dir),
                "variant": args.variant,
                "context_window": args.context_window,
                "use_4bit": args.use_4bit,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if eval_ds is not None:
        eval_metrics = trainer.evaluate()
        (output_dir / "eval_metrics.json").write_text(
            json.dumps(eval_metrics, indent=2), encoding="utf-8"
        )
        print("Eval metrics:", eval_metrics)

    print(f"Feature dir: {feature_dir}")
    print(f"Context window: {args.context_window}")
    print(f"Saved adapter -> {output_dir / 'adapter_model'}")


if __name__ == "__main__":
    main()
