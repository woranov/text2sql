"""Fine-tune a Qwen3.5 LoRA adapter on one assembled trajectory corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlslm.agent.conditions import Condition, add_condition_flags
from sqlslm.agent.prompts import render_sft_system_prompt
from sqlslm.training.sft import (
    IGNORE_INDEX,
    QWEN3_5_LANGUAGE_LORA_TARGETS,
    assert_no_truncation,
    tokenize_sft_example,
)

DEFAULT_MODEL = "qwen/Qwen3.5-9B"
DEFAULT_MAX_LENGTH = 32_768
CONDITION_BY_TOOL_NAMES = {frozenset(c.tools): c for c in Condition}


def _training_condition(row: dict[str, Any]) -> Condition:
    tool_names = frozenset(tool["function"]["name"] for tool in row["tools"])
    called = {call["function"]["name"] for message in row["messages"] for call in message.get("tool_calls") or ()}
    if unavailable := called - tool_names:
        raise ValueError(f"{row['question_id']} calls unavailable tools: {sorted(unavailable)}.")
    try:
        condition = CONDITION_BY_TOOL_NAMES[tool_names]
    except KeyError:
        raise ValueError(f"Unsupported training tools: {sorted(tool_names)}") from None

    messages = row["messages"]
    if not messages or messages[0]["role"] != "system":
        raise ValueError(f"Expected {row['question_id']} to begin with a system message.")
    if messages[0]["content"] != render_sft_system_prompt(tools=condition.tools):
        raise ValueError(f"System prompt for {row['question_id']} differs from the {condition} SFT evaluation prompt.")
    return condition


def _training_order(args: argparse.Namespace, ids: list[str]) -> list[list[int]]:
    """Record the exact shuffle and verify it before continuing a run."""
    with args.dataset.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    orders = []
    for epoch in range(math.ceil(args.epochs)):
        indices = list(range(len(ids)))
        random.Random(args.data_seed + epoch).shuffle(indices)
        orders.append(indices)
    expected = {
        "dataset_sha256": digest,
        "row_count": len(ids),
        "seed": args.seed,
        "data_seed": args.data_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "order_indices_by_epoch": orders,
        "order_ids_by_epoch": [[ids[i] for i in order] for order in orders],
    }
    path = args.output_dir / "training_order.json"
    if args.resume_from_checkpoint is not None:
        original = args.resume_from_checkpoint.parent / "training_order.json"
        if not original.is_file():
            raise FileNotFoundError(f"Cannot verify checkpoint order without {original}")
    else:
        original = path
    for existing in {original, path}:
        if not existing.exists():
            continue
        saved = json.loads(existing.read_bytes())
        differences = [key for key, value in expected.items() if saved.get(key) != value]
        if differences:
            raise ValueError(f"Training order mismatch in {existing}: {differences}.")
    if not path.exists():
        manifest = {"dataset_path": str(args.dataset.resolve()), **expected}
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return orders


@dataclass
class EpochSampler:
    """Accelerate sets the epoch before iteration, including after a checkpoint restart."""

    orders: list[list[int]]
    epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        return iter(self.orders[self.epoch])

    def __len__(self) -> int:
        return len(self.orders[0])


@dataclass
class AssistantOnlyCollator:
    pad_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        lengths = [len(row["input_ids"]) for row in features]
        width = math.ceil(max(lengths) / 8) * 8

        def padded(key, fill, dtype):
            rows = [row[key] + [fill] * (width - len(row[key])) for row in features]
            return torch.tensor(rows, dtype=dtype)

        return {
            "input_ids": padded("input_ids", self.pad_id, torch.long),
            "labels": padded("labels", IGNORE_INDEX, torch.long),
            "loss_weights": padded("loss_weights", 0.0, torch.float),
            "attention_mask": (torch.arange(width) < torch.tensor(lengths)[:, None]).long(),
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="One condition's assembled training corpus.")
    parser.add_argument("output_dir", type=Path)
    add_condition_flags(parser)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=12)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument(
        "--report-to", choices=("none", "wandb"), default="wandb" if os.getenv("WANDB_API_KEY", "").strip() else "none"
    )
    parser.add_argument("--run-name", default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Run this entry point in the Runpod image with the pinned SFT dependencies.") from exc
    args.data_seed = args.seed if args.data_seed is None else args.data_seed
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if (
        min(
            args.epochs,
            args.learning_rate,
            args.batch_size,
            args.gradient_accumulation_steps,
            args.lora_rank,
            args.lora_alpha,
            args.save_steps,
            args.save_total_limit,
            args.max_length,
        )
        <= 0
    ):
        raise ValueError("Training sizes, epochs, learning rate and LoRA settings must be positive.")
    if args.resume_from_checkpoint is not None and not args.resume_from_checkpoint.is_dir():
        raise FileNotFoundError(args.resume_from_checkpoint)
    if args.report_to == "wandb":
        try:
            import wandb  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("--report-to=wandb requires wandb.") from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer needs a pad token before collation.")
    source_dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    ids = list(source_dataset["question_id"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty corpus with unique question IDs.")
    condition = args.condition or _training_condition(source_dataset[0])

    def prepare_row(row: dict[str, Any]) -> dict[str, Any]:
        actual = _training_condition(row)
        if actual != condition:
            raise ValueError(f"Expected {condition}, found {actual} for {row['question_id']}.")
        tokenized = tokenize_sft_example(tokenizer, messages=row["messages"], tools=row["tools"])
        assert_no_truncation(
            token_count=len(tokenized["input_ids"]), max_length=args.max_length, question_id=row["question_id"]
        )
        return tokenized

    dataset = source_dataset.map(
        prepare_row,
        remove_columns=source_dataset.column_names,
        load_from_cache_file=False,  # Revalidate stored prompts even when only the renderer changed.
        desc="Rendering trajectories and building assistant-only labels",
    )
    orders = _training_order(args, ids)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        quantization_config=quantization_config,
        device_map={"": local_rank},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=QWEN3_5_LANGUAGE_LORA_TARGETS,
    )
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        data_seed=args.data_seed,
        report_to=args.report_to,
        run_name=args.run_name,
        # ``loss_weights`` is consumed by TokenWeightedSFTTrainer.compute_loss,
        # not by the model's forward signature. Keep it available to the
        # custom collator instead of letting Trainer discard it first.
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    class TokenWeightedSFTTrainer(SFTTrainer):
        """Apply per-token loss weights while retaining the full agent trajectory context."""

        def _get_train_sampler(self, train_dataset=None):
            return EpochSampler(orders)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            import torch.nn.functional as F

            loss_weights = inputs.pop("loss_weights")
            labels = inputs.pop("labels")
            shift_labels = labels[..., 1:]
            shift_weights = loss_weights[..., 1:]

            # A full long-context logits tensor is prohibitively large for
            # Qwen3.5's 248k-token vocabulary. Only positions that predict at
            # least one supervised token in the batch are needed. The model
            # applies its LM head to this sequence-index tensor directly.
            logit_positions = shift_labels.ne(IGNORE_INDEX).any(dim=0).nonzero(as_tuple=False).flatten()
            if logit_positions.numel() == 0:
                raise ValueError("Training batch contains no supervised assistant tokens.")
            outputs = model(**inputs, logits_to_keep=logit_positions)
            logits = outputs.logits

            selected_labels = shift_labels.index_select(1, logit_positions)
            selected_weights = shift_weights.index_select(1, logit_positions).to(dtype=logits.dtype)

            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                selected_labels.reshape(-1),
                reduction="none",
                ignore_index=IGNORE_INDEX,
            ).view_as(selected_labels)

            valid_tokens = selected_labels.ne(IGNORE_INDEX).to(dtype=logits.dtype)

            # Normalize each conversation separately before averaging the batch.
            totals = (token_loss * selected_weights).sum(dim=1)
            counts = (selected_weights * valid_tokens).sum(dim=1)
            loss = (totals / counts.clamp_min(1)).mean()

            return (loss, outputs) if return_outputs else loss

    trainer = TokenWeightedSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        data_collator=AssistantOnlyCollator(tokenizer.pad_token_id),
    )
    trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    )
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(args.output_dir / "final_adapter")


if __name__ == "__main__":
    main()
