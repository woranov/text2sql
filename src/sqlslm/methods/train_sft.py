from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlslm.methods.sft import IGNORE_INDEX, QWEN3_5_LANGUAGE_LORA_TARGETS, assert_no_truncation, tokenize_sft_example

DEFAULT_MODEL = "qwen/Qwen3.5-9B"
DEFAULT_MAX_LENGTH = 25_000


@dataclass
class AssistantOnlyCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8
    include_loss_weights: bool = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        if not features:
            raise ValueError("Cannot collate an empty batch.")
        longest = max(len(feature["input_ids"]) for feature in features)
        padded_length = ((longest + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer needs a pad token before collation.")

        input_ids: list[list[int]] = []
        labels: list[list[int]] = []
        attention_mask: list[list[int]] = []
        loss_weights: list[list[float]] = []
        for feature in features:
            length = len(feature["input_ids"])
            padding = padded_length - length
            input_ids.append([*feature["input_ids"], *([pad_id] * padding)])
            labels.append([*feature["labels"], *([IGNORE_INDEX] * padding)])
            attention_mask.append([1] * length + [0] * padding)
            if self.include_loss_weights:
                feature_weights = feature["loss_weights"]
                loss_weights.append([*feature_weights, *([0.0] * padding)])

        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if self.include_loss_weights:
            batch["loss_weights"] = torch.tensor(loss_weights, dtype=torch.float)
        return batch


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QLoRA SFT for one assembled Qwen3.5 trajectory corpus.")
    parser.add_argument("dataset", type=Path, help="Assembled fine_tuning_traces.jsonl.")
    parser.add_argument("output_dir", type=Path, help="Directory in which to save checkpoints and the adapter.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--save-strategy", choices=("epoch", "steps"), default="epoch")
    parser.add_argument(
        "--save-steps",
        type=int,
        default=50,
        help="Optimizer-step interval used when --save-strategy=steps.",
    )
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Trainer checkpoint directory to resume, for example OUTPUT_DIR/checkpoint-150.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", choices=("none", "wandb"), default="none")
    parser.add_argument("--run-name", default=None, help="Optional run name used by the configured metrics reporter.")
    parser.add_argument(
        "--terminal-answer-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Relative SFT loss weight for the final assistant turn in every full trajectory. "
            "Use a value greater than 1 to emphasize correct termination and final SQL without removing "
            "tool-use supervision."
        ),
    )
    return parser


def main() -> None:
    try:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training  # pyright: ignore[reportMissingImports]
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer  # pyright: ignore[reportMissingImports]

        from datasets import load_dataset  # pyright: ignore[reportAttributeAccessIssue]
    except ImportError as exc:
        raise RuntimeError("Run this entry point in the Runpod image with the pinned SFT dependencies.") from exc

    args = _build_parser().parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if args.save_steps <= 0:
        raise ValueError("--save-steps must be positive.")
    if args.save_total_limit <= 0:
        raise ValueError("--save-total-limit must be positive.")
    if args.terminal_answer_loss_weight <= 0:
        raise ValueError("--terminal-answer-loss-weight must be positive.")
    if args.resume_from_checkpoint is not None and not args.resume_from_checkpoint.is_dir():
        raise FileNotFoundError(args.resume_from_checkpoint)
    if args.report_to == "wandb":
        try:
            import wandb  # noqa: F401  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError("--report-to=wandb requires the optional wandb package.") from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")

    def prepare_row(row: dict[str, Any]) -> dict[str, list[int] | list[float]]:
        tokenized = tokenize_sft_example(
            tokenizer,
            messages=row["messages"],
            tools=row["tools"],
            terminal_assistant_loss_weight=args.terminal_answer_loss_weight,
        )
        assert_no_truncation(
            token_count=len(tokenized["input_ids"]),
            max_length=args.max_length,
            question_id=row["question_id"],
        )
        return tokenized

    dataset = dataset.map(
        prepare_row,
        remove_columns=dataset.column_names,
        desc="Rendering trajectories and building assistant-only labels",
    )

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
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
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
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        data_seed=args.seed,
        report_to=args.report_to,
        run_name=args.run_name,
        remove_unused_columns=True,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    class TerminalWeightedSFTTrainer(SFTTrainer):
        """Apply per-token loss weights while retaining the full agent trajectory context."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            import torch.nn.functional as F

            loss_weights = inputs.pop("loss_weights")
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_weights = loss_weights[..., 1:].contiguous().to(dtype=shift_logits.dtype)
            token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=IGNORE_INDEX,
            ).view_as(shift_labels)
            valid_tokens = shift_labels.ne(IGNORE_INDEX).to(dtype=shift_logits.dtype)
            loss = (token_loss * shift_weights).sum() / (shift_weights * valid_tokens).sum().clamp_min(1)
            return (loss, outputs) if return_outputs else loss

    trainer_class = TerminalWeightedSFTTrainer if args.terminal_answer_loss_weight != 1.0 else SFTTrainer
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        data_collator=AssistantOnlyCollator(
            tokenizer,
            include_loss_weights=args.terminal_answer_loss_weight != 1.0,
        ),
    )
    trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    )
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(args.output_dir / "final_adapter")


if __name__ == "__main__":
    main()
