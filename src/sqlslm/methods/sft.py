from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

IGNORE_INDEX = -100
SFT_SYSTEM_PROMPT = """\
You are an expert data engineer and SQL specialist. Given a database schema and a natural-language question, produce a correct, executable SQL query that answers the question.

Carefully reason about the schema, joins, filters, aggregation, and SQL semantics before finalizing your answer. Use any available tools when they are helpful for understanding the schema or validating the query.

Your final SQL must:
* use only schema elements that exist in the provided database;
* precisely answer the requested question without unnecessary output columns;
* use syntax valid for the specified database engine;
* correctly handle joins, aggregation, NULL values, and other relevant SQL semantics.

Your final answer must use exactly this format:

[Your reasoning]
<answer>
```sql
-- final SQL query
```
</answer>
"""  # noqa: E501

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


def qwen_assistant_message_spans(tokenizer: Any, input_ids: Sequence[int]) -> list[tuple[int, int]]:
    """Return token spans for Qwen assistant content, including each message end token."""
    assistant_header = _encoded_ids(tokenizer, "<|im_start|>assistant\n")
    message_end = _encoded_ids(tokenizer, "<|im_end|>")
    if len(message_end) != 1:
        raise ValueError(f"Expected <|im_end|> to be one token, got {message_end}.")

    token_ids = list(input_ids)
    end_id = message_end[0]
    spans: list[tuple[int, int]] = []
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

        spans.append((content_start, content_end + 1))
        index = content_end + 1

    if not spans:
        raise ValueError("Rendered conversation contains no assistant message.")
    return spans


def qwen_assistant_labels(tokenizer: Any, input_ids: Sequence[int]) -> list[int]:
    """Mask everything except Qwen assistant content and its end-of-message token.

    This does not depend on Jinja ``generation`` blocks. Qwen tool responses are
    rendered inside user messages, so they remain masked along with system and
    ordinary user content.
    """
    token_ids = list(input_ids)
    labels = [IGNORE_INDEX] * len(token_ids)
    for content_start, content_end in qwen_assistant_message_spans(tokenizer, token_ids):
        labels[content_start:content_end] = token_ids[content_start:content_end]
    return labels


def assistant_loss_weights(
    labels: Sequence[int],
    assistant_spans: Sequence[tuple[int, int]],
    *,
    terminal_assistant_loss_weight: float,
) -> list[float]:
    """Build per-token weights, upweighting only the terminal assistant turn."""
    if terminal_assistant_loss_weight <= 0:
        raise ValueError("terminal_assistant_loss_weight must be positive.")

    weights = [float(label != IGNORE_INDEX) for label in labels]
    if terminal_assistant_loss_weight == 1.0:
        return weights

    final_start, final_end = assistant_spans[-1]
    for index in range(final_start, final_end):
        if labels[index] != IGNORE_INDEX:
            weights[index] = terminal_assistant_loss_weight
    return weights


def tokenize_sft_example(
    tokenizer: Any,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    terminal_assistant_loss_weight: float = 1.0,
) -> dict[str, list[int] | list[float]]:
    """Render one trajectory and create explicit assistant-only SFT labels."""
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
    )
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    input_ids = list(cast(Sequence[int], input_ids))
    assistant_spans = qwen_assistant_message_spans(tokenizer, input_ids)
    labels = qwen_assistant_labels(tokenizer, input_ids)
    loss_weights = assistant_loss_weights(
        labels,
        assistant_spans,
        terminal_assistant_loss_weight=terminal_assistant_loss_weight,
    )

    expected_messages = sum(message.get("role") == "assistant" for message in messages)
    message_end_id = _encoded_ids(tokenizer, "<|im_end|>")[0]
    supervised_messages = sum(label == message_end_id for label in labels)
    if supervised_messages != expected_messages:
        raise ValueError(
            f"Assistant mask covers {supervised_messages} messages, but source conversation has {expected_messages}."
        )

    return {"input_ids": input_ids, "labels": labels, "loss_weights": loss_weights}


def assert_no_truncation(*, token_count: int, max_length: int, question_id: str) -> None:
    if token_count > max_length:
        raise ValueError(
            f"Trajectory {question_id} has {token_count:,} tokens, exceeding max_length={max_length:,}. Dropping it "
            + "explicitly is safer than truncating a tool trajectory."
        )
