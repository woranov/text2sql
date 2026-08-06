from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

IGNORE_INDEX = -100
SFT_SYSTEM_PROMPT = (
    "You are a data science expert. Below, you are provided with a database schema and a natural language "
    "question. Your task is to understand the schema and generate a valid SQL query to answer the question."
)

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


def _encoded_ids(tokenizer: Any, text: str) -> list[int]:
    return cast(list[int], tokenizer.encode(text, add_special_tokens=False))


def qwen_assistant_labels(tokenizer: Any, input_ids: Sequence[int]) -> list[int]:
    """Mask everything except Qwen assistant content and its end-of-message token.

    This does not depend on Jinja ``generation`` blocks. Qwen tool responses are
    rendered inside user messages, so they remain masked along with system and
    ordinary user content.
    """
    assistant_header = _encoded_ids(tokenizer, "<|im_start|>assistant\n")
    message_end = _encoded_ids(tokenizer, "<|im_end|>")
    if len(message_end) != 1:
        raise ValueError(f"Expected <|im_end|> to be one token, got {message_end}.")

    token_ids = list(input_ids)
    labels = [IGNORE_INDEX] * len(token_ids)
    end_id = message_end[0]
    assistant_messages = 0
    index = 0
    while index <= len(token_ids) - len(assistant_header):
        if token_ids[index : index + len(assistant_header)] != assistant_header:
            index += 1
            continue

        content_start = index + len(assistant_header)
        try:
            content_end = token_ids.index(end_id, content_start)
        except ValueError:
            raise ValueError("Assistant message has no closing <|im_end|> token.")

        labels[content_start : content_end + 1] = token_ids[content_start : content_end + 1]
        assistant_messages += 1
        index = content_end + 1

    if assistant_messages == 0:
        raise ValueError("Rendered conversation contains no assistant message.")
    return labels


def tokenize_sft_example(
    tokenizer: Any,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, list[int]]:
    """Render one trajectory and create explicit assistant-only SFT labels."""
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
    )
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    input_ids = list(cast(Sequence[int], input_ids))
    labels = qwen_assistant_labels(tokenizer, input_ids)

    expected_messages = sum(message.get("role") == "assistant" for message in messages)
    message_end_id = _encoded_ids(tokenizer, "<|im_end|>")[0]
    supervised_messages = sum(label == message_end_id for label in labels)
    if supervised_messages != expected_messages:
        raise ValueError(
            f"Assistant mask covers {supervised_messages} messages, but source conversation has {expected_messages}."
        )

    return {"input_ids": input_ids, "labels": labels}


def assert_no_truncation(*, token_count: int, max_length: int, question_id: str) -> None:
    if token_count > max_length:
        raise ValueError(
            f"Trajectory {question_id} has {token_count:,} tokens, exceeding max_length={max_length:,}. Dropping it "
            + "explicitly is safer than truncating a tool trajectory."
        )
