"""Qwen3.5 assistant-only supervision for assembled SQL trajectories."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, TypedDict

IGNORE_INDEX = -100


_SQL_BLOCK = re.compile(r"```sql\s*\n.*?```", flags=re.IGNORECASE | re.DOTALL)
# Every linear projection in Qwen3.5's language model, including the gated-delta
# layers. These suffixes deliberately do not match the vision encoder's qkv,
# proj, or linear_fc* modules.
QWEN3_5_LANGUAGE_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class TokenizedExampleRow(TypedDict):
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]


def qwen_assistant_message_spans(tokenizer: Any, input_ids: list[int]) -> list[tuple[int, int]]:
    """Include the assistant end token, excluding role headers and tool responses."""
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    (end_id,) = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    spans = []
    cursor = 0
    while cursor < len(input_ids):
        try:
            start = input_ids.index(header[0], cursor)
        except ValueError:
            break
        cursor = start + len(header)
        if input_ids[start:cursor] != header:
            continue
        try:
            end = input_ids.index(end_id, cursor) + 1
        except ValueError:
            raise ValueError("Assistant message has no closing <|im_end|> token.") from None
        spans.append((cursor, end))
        cursor = end
    return spans


def tokenize_sft_example(
    tokenizer: Any,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> TokenizedExampleRow:
    """Give the final response and reasoning/answer delimiters twice the ordinary assistant weight."""
    assistants = [m for m in messages if m["role"] == "assistant"]
    if not assistants or messages[-1] is not assistants[-1] or assistants[-1].get("tool_calls"):
        raise ValueError("Expected the trajectory to end with an assistant answer.")
    answer = assistants[-1]["content"].rsplit("<answer>", 1)
    if len(answer) != 2 or len(_SQL_BLOCK.findall(answer[1])) != 1:
        raise ValueError("Expected exactly one final SQL block inside <answer>.")

    encoded = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=False)
    ids = list(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)
    spans = qwen_assistant_message_spans(tokenizer, ids)
    if len(spans) != len(assistants):
        raise ValueError("Rendered assistant spans do not match the source conversation.")

    markers = [
        tokenizer.encode(text, add_special_tokens=False)
        for text in ("<reasoning>", "</reasoning>", "<answer>", "</answer>")
    ]
    (open_call,) = tokenizer.encode("<tool_call>", add_special_tokens=False)
    (close_call,) = tokenizer.encode("</tool_call>", add_special_tokens=False)
    labels = [IGNORE_INDEX] * len(ids)
    weights = [0.0] * len(ids)
    for message, (start, end) in zip(assistants, spans, strict=True):
        tokens = ids[start:end]
        calls = len(message.get("tool_calls") or ())
        if tokens.count(open_call) != calls or tokens.count(close_call) != calls:
            raise ValueError("Rendered tool calls do not match the source conversation.")
        labels[start:end] = tokens
        if message is assistants[-1]:
            weights[start:end] = [2.0] * len(tokens)
            continue

        weights[start:end] = [1.0] * len(tokens)
        for marker in markers:
            cursor = start
            while cursor < end:
                try:
                    pos = ids.index(marker[0], cursor, end)
                except ValueError:
                    break
                if ids[pos : pos + len(marker)] == marker:
                    weights[pos : pos + len(marker)] = [2.0] * len(marker)
                cursor = pos + 1

    return {"input_ids": ids, "labels": labels, "loss_weights": weights}


def assert_no_truncation(*, token_count: int, max_length: int, question_id: str) -> None:
    if token_count > max_length:
        raise ValueError(
            f"Trajectory {question_id} has {token_count:,} tokens, exceeding max_length={max_length:,}. Dropping it "
            + "explicitly is safer than truncating a tool trajectory."
        )
