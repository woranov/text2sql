from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlslm.methods.sft import (
    IGNORE_INDEX,
    QWEN3_5_LANGUAGE_LORA_TARGETS,
    SFT_SYSTEM_PROMPT,
    SftLossWeights,
    assert_no_truncation,
    render_comprehensive_eval_system_prompt,
    tokenize_sft_example,
)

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
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--save-strategy", choices=("epoch", "steps"), default="steps")
    parser.add_argument(
        "--save-steps",
        type=int,
        default=100,
        help="Optimizer-step interval used when --save-strategy=steps.",
    )
    parser.add_argument("--save-total-limit", type=int, default=4)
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
        "--intermediate-reasoning-loss-weight",
        type=float,
        default=0.5,
        help="Relative loss weight for assistant reasoning before the terminal answer.",
    )
    parser.add_argument(
        "--tool-call-loss-weight",
        type=float,
        default=1.0,
        help="Relative loss weight for native tool-call spans inside intermediate assistant messages.",
    )
    parser.add_argument(
        "--final-reasoning-loss-weight",
        type=float,
        default=2.0,
        help="Relative loss weight for reasoning in the terminal assistant message.",
    )
    parser.add_argument(
        "--format-loss-weight",
        type=float,
        default=6.0,
        help="Relative loss weight for reasoning/answer protocol markers and the terminal end-of-message token.",
    )
    parser.add_argument(
        "--sql-loss-weight",
        type=float,
        default=6.0,
        help="Relative loss weight for every fenced SQL block in assistant reasoning and the terminal answer.",
    )
    parser.add_argument(
        "--add-final-answer-only-view",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add one copy of every trajectory whose context is unchanged but whose labels supervise only "
            "the terminal reasoning and SQL."
        ),
    )
    parser.add_argument(
        "--final-answer-view-system-prompt-preset",
        choices=("original", "sft", "comprehensive"),
        default="original",
        help=(
            "System prompt used by the final-answer-only view. 'original' preserves the trajectory prompt; "
            "'sft' replaces it with SFT_SYSTEM_PROMPT; 'comprehensive' uses the evaluation-style comprehensive prompt."
        ),
    )
    parser.add_argument(
        "--terminal-answer-loss-weight",
        type=float,
        default=None,
        help="Deprecated compatibility option: override both final reasoning and final SQL weights.",
    )
    return parser


def main() -> None:
    try:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training  # pyright: ignore[reportMissingImports]
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer  # pyright: ignore[reportMissingImports]

        from datasets import concatenate_datasets, load_dataset  # pyright: ignore[reportAttributeAccessIssue]
    except ImportError as exc:
        raise RuntimeError("Run this entry point in the Runpod image with the pinned SFT dependencies.") from exc

    args = _build_parser().parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if args.save_steps <= 0:
        raise ValueError("--save-steps must be positive.")
    if args.save_total_limit <= 0:
        raise ValueError("--save-total-limit must be positive.")
    if args.terminal_answer_loss_weight is not None:
        args.final_reasoning_loss_weight = args.terminal_answer_loss_weight
        args.sql_loss_weight = args.terminal_answer_loss_weight
    loss_weight_config = SftLossWeights(
        intermediate_reasoning=args.intermediate_reasoning_loss_weight,
        tool_call=args.tool_call_loss_weight,
        final_reasoning=args.final_reasoning_loss_weight,
        format=args.format_loss_weight,
        sql=args.sql_loss_weight,
    )
    loss_weight_config.validate()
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

    source_dataset = load_dataset("json", data_files=str(args.dataset), split="train")

    def prepare_row(
        row: dict[str, Any],
        *,
        supervise_only_final: bool,
        system_prompt_preset: str = "original",
    ) -> TokenizedExampleRow:
        messages = [dict(message) for message in row["messages"]]
        if system_prompt_preset != "original":
            if not messages or messages[0].get("role") != "system":
                raise ValueError(f"Expected {row['question_id']} to begin with a system message.")
            if system_prompt_preset == "sft":
                messages[0]["content"] = SFT_SYSTEM_PROMPT
            elif system_prompt_preset == "comprehensive":
                tool_names = [tool["function"]["name"] for tool in row["tools"]]
                messages[0]["content"] = render_comprehensive_eval_system_prompt(tools=tool_names)
            else:
                raise ValueError(f"Unsupported system prompt preset: {system_prompt_preset!r}")

        tokenized = tokenize_sft_example(
            tokenizer,
            messages=messages,
            tools=row["tools"],
            loss_weight_config=loss_weight_config,
            supervise_only_final=supervise_only_final,
        )
        assert_no_truncation(
            token_count=len(tokenized["input_ids"]),
            max_length=args.max_length,
            question_id=row["question_id"],
        )
        return tokenized

    dataset = source_dataset.map(
        functools.partial(
            prepare_row,
            supervise_only_final=False,
            system_prompt_preset="original",
        ),
        remove_columns=source_dataset.column_names,
        desc="Rendering trajectories and building assistant-only labels",
    )
    if args.add_final_answer_only_view:
        final_answer_dataset = source_dataset.map(
            functools.partial(
                prepare_row,
                supervise_only_final=True,
                system_prompt_preset=args.final_answer_view_system_prompt_preset,
            ),
            remove_columns=source_dataset.column_names,
            desc="Building final-answer-only training views",
        )
        dataset = concatenate_datasets((dataset, final_answer_dataset)).shuffle(seed=args.seed)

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
        # ``loss_weights`` is consumed by TokenWeightedSFTTrainer.compute_loss,
        # not by the model's forward signature. Keep it available to the
        # custom collator instead of letting Trainer discard it first.
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    class TokenWeightedSFTTrainer(SFTTrainer):
        """Apply per-token loss weights while retaining the full agent trajectory context."""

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
            loss = (token_loss * selected_weights).sum() / (selected_weights * valid_tokens).sum().clamp_min(1)
            return (loss, outputs) if return_outputs else loss

    trainer_class = TokenWeightedSFTTrainer if not loss_weight_config.is_uniform else SFTTrainer
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        data_collator=AssistantOnlyCollator(
            tokenizer,
            include_loss_weights=not loss_weight_config.is_uniform,
        ),
    )
    trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    )
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(args.output_dir / "final_adapter")


if __name__ == "__main__":
    main()
