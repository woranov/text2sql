from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlslm.methods.sft import (
    IGNORE_INDEX,
    QWEN3_5_LANGUAGE_LORA_TARGETS,
    SftLossWeights,
    assert_no_truncation,
    render_comprehensive_eval_system_prompt,
    render_sft_system_prompt,
    tokenize_sft_example,
    tool_response_is_error,
)

DEFAULT_MODEL = "qwen/Qwen3.5-9B"
DEFAULT_MAX_LENGTH = 25_000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_strings(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _build_training_order_manifest(
    *,
    dataset_path: Path,
    training_example_ids: list[str],
    seed: int,
    data_seed: int,
    epochs: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int,
    final_answer_only_view: bool,
    system_prompt_preset: str = "original",
    first_tool_action_view_fraction: float = 0.0,
    first_tool_action_view_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build a reproducible random order and retain enough metadata to audit it.

    The explicit permutation avoids depending on Trainer/PyTorch RNG state for
    post-hoc reconstruction. The seed still controls the randomness; the saved
    permutation makes the exact sampled examples independently inspectable.
    """
    if not training_example_ids:
        raise ValueError("The training dataset is empty.")
    if epochs <= 0:
        raise ValueError("--epochs must be positive.")

    row_count = len(training_example_ids)
    epoch_count = max(1, math.ceil(epochs))
    orders: list[list[int]] = []
    ordered_ids: list[list[str]] = []
    for epoch in range(epoch_count):
        indices = list(range(row_count))
        random.Random(data_seed + epoch).shuffle(indices)
        orders.append(indices)
        ordered_ids.append([training_example_ids[index] for index in indices])

    extended_config = system_prompt_preset != "original" or first_tool_action_view_fraction > 0
    manifest = {
        "version": 2 if extended_config else 1,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": _sha256_file(dataset_path),
        "training_example_ids_sha256": _sha256_strings(training_example_ids),
        "row_count": row_count,
        "seed": seed,
        "data_seed": data_seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "world_size": world_size,
        "epoch_count": epoch_count,
        "final_answer_only_view": final_answer_only_view,
        "training_example_ids": training_example_ids,
        "order_indices_by_epoch": orders,
        "order_ids_by_epoch": ordered_ids,
    }
    if extended_config:
        manifest.update(
            {
                "system_prompt_preset": system_prompt_preset,
                "first_tool_action_view_fraction": first_tool_action_view_fraction,
                "first_tool_action_view_ids": first_tool_action_view_ids or [],
            }
        )
    return manifest


def _write_or_validate_training_order(
    path: Path,
    *,
    expected: dict[str, Any],
    resuming: bool = False,
) -> dict[str, Any]:
    """Create the order manifest once, or reject a mismatched resumed run."""
    if path.exists():
        actual = json.loads(path.read_text(encoding="utf-8"))
        keys = (
            "version",
            "dataset_sha256",
            "training_example_ids_sha256",
            "row_count",
            "seed",
            "data_seed",
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "world_size",
            "final_answer_only_view",
            "training_example_ids",
            "order_indices_by_epoch",
            "order_ids_by_epoch",
        )
        if expected.get("version", 1) >= 2:
            keys += (
                "system_prompt_preset",
                "first_tool_action_view_fraction",
                "first_tool_action_view_ids",
            )
        mismatches = [key for key in keys if actual.get(key) != expected.get(key)]
        if mismatches:
            raise ValueError(
                f"Existing training order does not match this run at {path}: {mismatches}. "
                "Use a new output directory or restore the original dataset/config."
            )
        return actual

    if resuming:
        raise FileNotFoundError(
            f"Cannot safely resume without the original training order manifest at {path}. "
            "The checkpoint may have been trained with a different sampler order; start a new run "
            "or restore training_order.json from that run."
        )

    path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return expected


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


def _select_first_tool_action_views(
    rows: Iterable[dict[str, Any]],
    *,
    fraction: float,
    data_seed: int,
) -> tuple[list[int], list[str], int]:
    """Select a stable exact-size subset whose first action is a non-failed tool call."""
    eligible: list[tuple[str, int, str]] = []
    for source_index, row in enumerate(rows):
        question_id = str(row["question_id"])
        first_assistant_index = next(
            (index for index, message in enumerate(row["messages"]) if message.get("role") == "assistant"),
            None,
        )
        first_assistant = row["messages"][first_assistant_index] if first_assistant_index is not None else None
        if first_assistant is None or not first_assistant.get("tool_calls"):
            continue

        first_responses: list[dict[str, Any]] = []
        response_index = first_assistant_index + 1
        while response_index < len(row["messages"]) and row["messages"][response_index].get("role") == "tool":
            first_responses.append(row["messages"][response_index])
            response_index += 1
        if any(tool_response_is_error(response) for response in first_responses):
            continue

        selection_key = hashlib.sha256(f"{data_seed}:{question_id}".encode()).hexdigest()
        eligible.append((selection_key, source_index, question_id))

    selected_count = min(len(eligible), math.ceil(len(eligible) * fraction))
    selected = sorted(eligible)[:selected_count]
    return (
        [source_index for _, source_index, _ in selected],
        [question_id for _, _, question_id in selected],
        len(eligible),
    )


def _truncate_after_first_tool_action(row: dict[str, Any]) -> dict[str, Any]:
    messages = row["messages"]
    first_assistant_index = next(index for index, message in enumerate(messages) if message.get("role") == "assistant")
    first_assistant = messages[first_assistant_index]
    if not first_assistant.get("tool_calls"):
        raise ValueError(f"Selected {row['question_id']} without a first tool action.")
    return {
        **row,
        "messages": messages[: first_assistant_index + 1],
        "first_tool_action_view": True,
    }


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
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA adapter rank. The default preserves the existing training setup.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=None,
        help="LoRA alpha. Defaults to 2 * --lora-rank, preserving the current alpha/rank ratio.",
    )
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
    parser.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Seed for the reproducible example sampler; defaults to --seed.",
    )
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
        "--tool-format-loss-weight",
        type=float,
        default=None,
        help=(
            "Relative loss weight for native <tool_call>, <function>, and <parameter> delimiter tokens. "
            "Defaults to --tool-call-loss-weight."
        ),
    )
    parser.add_argument(
        "--failed-tool-call-loss-weight",
        type=float,
        default=0.25,
        help="Relative loss weight for a tool-call span whose immediate tool response is an explicit error.",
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
        help="Shared fallback weight for fenced SQL blocks when intermediate/terminal SQL weights are omitted.",
    )
    parser.add_argument(
        "--intermediate-sql-loss-weight",
        type=float,
        default=None,
        help="Relative loss weight for fenced SQL blocks in non-terminal assistant messages.",
    )
    parser.add_argument(
        "--terminal-sql-loss-weight",
        type=float,
        default=None,
        help="Relative loss weight for the fenced SQL block in the terminal assistant message.",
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
        "--system-prompt-preset",
        choices=("original", "sft", "comprehensive"),
        default="original",
        help="System prompt used for every full-trajectory training row.",
    )
    parser.add_argument(
        "--first-tool-action-view-fraction",
        type=float,
        default=0.0,
        help=(
            "Deterministic fraction of eligible trajectories to duplicate only through their first native "
            "tool call. The truncated view retains the real system/user context and complete first action."
        ),
    )
    parser.add_argument(
        "--final-answer-view-system-prompt-preset",
        choices=("original", "sft", "comprehensive"),
        default="original",
        help=(
            "System prompt used by the final-answer-only view. 'original' preserves the trajectory prompt; "
            "'sft' renders the concise tool-aware SFT prompt; 'comprehensive' uses the evaluation-style "
            "comprehensive prompt."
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
    if args.data_seed is None:
        args.data_seed = args.seed
    if not 0.0 <= args.first_tool_action_view_fraction <= 1.0:
        raise ValueError("--first-tool-action-view-fraction must be between 0 and 1 inclusive.")
    if args.lora_rank <= 0:
        raise ValueError("--lora-rank must be positive.")
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_rank
    if lora_alpha <= 0:
        raise ValueError("--lora-alpha must be positive.")
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if args.save_steps <= 0:
        raise ValueError("--save-steps must be positive.")
    if args.save_total_limit <= 0:
        raise ValueError("--save-total-limit must be positive.")
    if args.terminal_answer_loss_weight is not None:
        args.final_reasoning_loss_weight = args.terminal_answer_loss_weight
        args.sql_loss_weight = args.terminal_answer_loss_weight
        args.intermediate_sql_loss_weight = args.terminal_answer_loss_weight
        args.terminal_sql_loss_weight = args.terminal_answer_loss_weight
    loss_weight_config = SftLossWeights(
        intermediate_reasoning=args.intermediate_reasoning_loss_weight,
        tool_call=args.tool_call_loss_weight,
        tool_format=args.tool_format_loss_weight,
        failed_tool_call=args.failed_tool_call_loss_weight,
        final_reasoning=args.final_reasoning_loss_weight,
        format=args.format_loss_weight,
        sql=args.sql_loss_weight,
        intermediate_sql=args.intermediate_sql_loss_weight,
        terminal_sql=args.terminal_sql_loss_weight,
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
                tool_names = [tool["function"]["name"] for tool in row["tools"]]
                messages[0]["content"] = render_sft_system_prompt(tools=tool_names)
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
            require_final_answer=not row.get("first_tool_action_view", False),
            example_loss_weight=(
                1.0
                if row.get("first_tool_action_view", False) or not args.use_example_loss_weights
                else EXAMPLE_WEIGHTS.get(str(row["question_id"]), row.get("example_loss_weight", 1.0))
            ),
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
            system_prompt_preset=args.system_prompt_preset,
        ),
        remove_columns=source_dataset.column_names,
        desc="Rendering trajectories and building assistant-only labels",
    )
    source_example_ids = [str(question_id) for question_id in source_dataset["question_id"]]
    dataset = dataset.add_column("training_example_id", source_example_ids)
    training_example_ids = list(source_example_ids)
    first_tool_action_view_ids: list[str] = []
    if args.first_tool_action_view_fraction > 0:
        selected_indices, first_tool_action_view_ids, eligible_count = _select_first_tool_action_views(
            source_dataset,
            fraction=args.first_tool_action_view_fraction,
            data_seed=args.data_seed,
        )
        first_action_source = source_dataset.select(selected_indices)
        first_action_source = first_action_source.map(
            _truncate_after_first_tool_action,
            desc="Truncating deterministic first-tool-action views",
        )
        first_action_dataset = first_action_source.map(
            functools.partial(
                prepare_row,
                supervise_only_final=False,
                system_prompt_preset=args.system_prompt_preset,
            ),
            remove_columns=first_action_source.column_names,
            desc="Building first-tool-action training views",
        )
        first_action_training_ids = [f"{question_id}::first-tool-action" for question_id in first_tool_action_view_ids]
        first_action_dataset = first_action_dataset.add_column("training_example_id", first_action_training_ids)
        dataset = concatenate_datasets((dataset, first_action_dataset))
        training_example_ids.extend(first_action_training_ids)
        print(
            f"Added {len(first_action_training_ids)} first-tool-action views from "
            f"{eligible_count} eligible trajectories."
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
        final_answer_ids = [f"{question_id}::final-answer-only" for question_id in source_example_ids]
        final_answer_dataset = final_answer_dataset.add_column("training_example_id", final_answer_ids)
        dataset = concatenate_datasets((dataset, final_answer_dataset))
        training_example_ids.extend(final_answer_ids)

    order_manifest = _build_training_order_manifest(
        dataset_path=args.dataset,
        training_example_ids=training_example_ids,
        seed=args.seed,
        data_seed=args.data_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        final_answer_only_view=args.add_final_answer_only_view,
        system_prompt_preset=args.system_prompt_preset,
        first_tool_action_view_fraction=args.first_tool_action_view_fraction,
        first_tool_action_view_ids=first_tool_action_view_ids,
    )
    order_manifest_path = args.output_dir / "training_order.json"
    order_manifest = _write_or_validate_training_order(
        order_manifest_path,
        expected=order_manifest,
        resuming=args.resume_from_checkpoint is not None,
    )
    print(
        f"Saved reproducible training order: {order_manifest_path} "
        f"({order_manifest['row_count']} rows, {order_manifest['epoch_count']} epoch order(s))"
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
        r=args.lora_rank,
        lora_alpha=lora_alpha,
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

        def __init__(self, *trainer_args, training_orders: list[list[int]], **trainer_kwargs):
            self._training_orders = training_orders
            super().__init__(*trainer_args, **trainer_kwargs)

        def _get_train_sampler(self, train_dataset=None):
            import torch

            dataset = train_dataset if train_dataset is not None else self.train_dataset
            if dataset is None:
                return None

            training_orders = self._training_orders

            class ReconstructableRandomSampler(torch.utils.data.Sampler[int]):
                def __init__(self, data_source, orders):
                    self.data_source = data_source
                    self.orders = orders
                    self.epoch = 0

                def __iter__(self):
                    if self.epoch >= len(self.orders):
                        raise RuntimeError("Training requested more epochs than were recorded in training_order.json.")
                    order = self.orders[self.epoch]
                    self.epoch += 1
                    if len(order) != len(self.data_source):
                        raise RuntimeError("Training order length no longer matches the training dataset.")
                    yield from order

                def __len__(self):
                    return len(self.data_source)

            return ReconstructableRandomSampler(dataset, training_orders)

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
        data_collator=AssistantOnlyCollator(tokenizer, include_loss_weights=True),
        training_orders=order_manifest["order_indices_by_epoch"],
    )
    trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    )
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(args.output_dir / "final_adapter")


if __name__ == "__main__":
    main()
