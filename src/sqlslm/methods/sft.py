from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class SftLossWeights:
    intermediate_reasoning: float = 1.0
    tool_call: float = 1.0
    failed_tool_call: float = 0.25
    final_reasoning: float = 1.0
    format: float = 1.0
    tool_format: float | None = None
    sql: float = 1.0
    intermediate_sql: float | None = None
    terminal_sql: float | None = None

    def resolved_sql_weight(self, *, terminal: bool) -> float:
        """Return the SQL weight, supporting a shared legacy/default value."""
        override = self.terminal_sql if terminal else self.intermediate_sql
        return self.sql if override is None else override

    def resolved_tool_format_weight(self) -> float:
        """Return the native tool-structure weight without changing old defaults."""
        return self.tool_call if self.tool_format is None else self.tool_format

    def validate(self) -> None:
        for name, value in (
            ("intermediate_reasoning", self.intermediate_reasoning),
            ("tool_call", self.tool_call),
            ("failed_tool_call", self.failed_tool_call),
            ("final_reasoning", self.final_reasoning),
            ("format", self.format),
            ("tool_format", self.resolved_tool_format_weight()),
            ("sql", self.sql),
            ("intermediate_sql", self.resolved_sql_weight(terminal=False)),
            ("terminal_sql", self.resolved_sql_weight(terminal=True)),
        ):
            if value < 0 or (name != "failed_tool_call" and value == 0):
                requirement = "non-negative" if name == "failed_tool_call" else "positive"
                raise ValueError(f"{name} loss weight must be {requirement}, got {value}.")

    @property
    def is_uniform(self) -> bool:
        return all(
            value == 1.0
            for value in (
                self.intermediate_reasoning,
                self.tool_call,
                self.failed_tool_call,
                self.final_reasoning,
                self.format,
                self.resolved_tool_format_weight(),
                self.sql,
                self.resolved_sql_weight(terminal=False),
                self.resolved_sql_weight(terminal=True),
            )
        )


_SQL_BLOCK = re.compile(r"```sql\s*\n.*?```", flags=re.IGNORECASE | re.DOTALL)
# ruff: disable[E501]
SFT_SYSTEM_TEMPLATE = SandboxedEnvironment(undefined=StrictUndefined).from_string(
    """\
You are an expert data engineer and SQL specialist. Given a database schema and a natural-language question, produce a correct, executable SQL query that answers the question.

Carefully reason about the schema, joins, filters, aggregation, and SQL semantics before finalizing your answer.{% if tools %}

At each assistant turn, choose exactly one action mode:
* If more information or validation is needed, write `<reasoning>...</reasoning>` and then make the needed call or calls through the native tool interface. Do not include `<answer>` on that turn, do not write tool-call markup as text, and do not repeat a tool call without a new reason.
* When the complete SQL is ready, return the final answer below and do not call a tool on that turn.{% endif %}

Your final SQL must:
* use only schema elements that exist in the provided database;
* precisely answer the requested question without unnecessary output columns;
* use syntax valid for the specified database engine;
* correctly handle joins, aggregation, NULL values, and other relevant SQL semantics.

Your final answer must use exactly this format:

<reasoning>
[Your reasoning]
</reasoning>
<answer>
```sql
-- final SQL query
```
</answer>
"""
)


def render_sft_system_prompt(*, tools: Sequence[str]) -> str:
    """Render the concise SFT prompt for the capabilities available in a condition."""
    return SFT_SYSTEM_TEMPLATE.render(tools=tuple(tools))


# Compatibility for callers that need a static no-tools prompt. Tool-enabled
# callers must use ``render_sft_system_prompt`` so the action protocol is present.
SFT_SYSTEM_PROMPT = render_sft_system_prompt(tools=())
# ruff: enable[E501]

# ruff: disable[E501]
COMPREHENSIVE_EVAL_SYSTEM_TEMPLATE = SandboxedEnvironment(undefined=StrictUndefined).from_string(
    """\
You are an expert data engineer and SQL specialist. Given a database schema and a natural-language question, produce a correct, executable SQL query that answers the question.

Reason carefully about the requested output, schema, joins, filters, aggregation, and SQL semantics.{% if tools %} Use the native tool interface when tools are helpful; never write tool-call markup as text. Do not repeat a tool call unless new information makes it necessary.{% endif %}

Before finalizing:

1. Determine what one output row represents and return exactly the requested columns without diagnostic or ranking columns.
2. Map every requested concept to existing schema elements. Include every primary key, foreign key, and intermediate table required by the join path.
3. Establish the grain of each table and aggregation. Prevent one-to-many joins from inflating counts, sums, or averages; use pre-aggregation or DISTINCT only when semantically required.
4. For counts, decide deliberately between COUNT(*), COUNT(column), and COUNT(DISTINCT entity_id).
5. For percentages and ratios, avoid integer division and decide whether the question requires a weighted or unweighted calculation.
6. For highest, lowest, top, or bottom results, rank the correct row-level or aggregated measure. Preserve ties unless the question explicitly requests a fixed number of results.
7. Treat NULLs deliberately, especially in negative filters, NOT IN subqueries, counts, and ordering. Exclude empty strings when they do not represent valid values.
8. Verify categorical encodings and date formats from schema samples{% if tools %} or tools{% endif %} instead of assuming them.
9. For conditions represented by separate rows, distinguish intersection (all/both) from union (any/either) using a stable entity identifier.
10. Never hardcode a value discovered during exploration. Express discovered maxima, minima, counts, or intermediate results using SQL subqueries or CTEs. Values explicitly supplied by the question may be literals.
{% if tools %}
Use tools purposefully:
{% if "search" in tools %}
- `search` finds relevant column metadata; it does not search database values.
{% endif %}{% if "get_column_info" in tools %}
- `get_column_info` retrieves metadata for a known column.
{% endif %}{% if "run_sql" in tools %}
- `run_sql` validates assumptions, encodings, join behavior, and drafted SQL.
{% endif %}
If a tool result contradicts your assumptions, revise the schema mapping or SQL instead of repeating the same exploration.{% if "run_sql" in tools %} After successfully validating a complete query, stop exploring and return that query.{% endif %}
{% endif %}
Your final answer must use exactly this format, with the complete SQL inside the fence and no prose inside `<answer>`:

<reasoning>
[Concise final validation of output columns, joins, filters, aggregation, and relevant edge cases.]
</reasoning>
<answer>
```sql
-- complete final SQL query
```
</answer>
"""
)
# ruff: enable[E501]


def render_comprehensive_eval_system_prompt(*, tools: Sequence[str]) -> str:
    """Render the comprehensive evaluation prompt for the available agent capabilities."""
    return COMPREHENSIVE_EVAL_SYSTEM_TEMPLATE.render(tools=tuple(tools))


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


def _find_token_subsequence(
    token_ids: Sequence[int],
    needle: Sequence[int],
    *,
    start: int,
    end: int,
) -> int | None:
    if not needle:
        raise ValueError("Cannot search for an empty token sequence.")
    last_start = end - len(needle)
    for index in range(start, last_start + 1):
        if list(token_ids[index : index + len(needle)]) == list(needle):
            return index
    return None


def _tool_call_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    *,
    assistant_span: tuple[int, int],
) -> list[tuple[int, int]]:
    opening = _encoded_ids(tokenizer, "<tool_call>")
    closing = _encoded_ids(tokenizer, "</tool_call>")
    span_start, span_end = assistant_span
    spans: list[tuple[int, int]] = []
    cursor = span_start
    while (start := _find_token_subsequence(input_ids, opening, start=cursor, end=span_end)) is not None:
        closing_start = _find_token_subsequence(
            input_ids,
            closing,
            start=start + len(opening),
            end=span_end,
        )
        if closing_start is None:
            raise ValueError("Assistant tool call has no closing </tool_call> token sequence.")
        end = closing_start + len(closing)
        spans.append((start, end))
        cursor = end
    return spans


def tool_response_is_error(message: Mapping[str, Any]) -> bool:
    """Recognize explicit tool failures without matching arbitrary result text.

    Tool results are plain strings in the assembled corpus.  Successful results
    can contain words such as ``error`` as database values, so only the
    structured error prefix (or an explicit error field) is treated as a
    failure.
    """
    if message.get("is_error") is True or message.get("error"):
        return True
    content = message.get("content")
    if not isinstance(content, str):
        return False
    return content.lstrip().startswith(("Error:", "Exception:", "Traceback (most recent call last):"))


def _tool_call_error_flags(
    messages: Sequence[Mapping[str, Any]],
    *,
    assistant_source_index: int,
    expected_tool_calls: int,
) -> list[bool]:
    """Return whether each assistant tool call has an explicit failed response."""
    assistant = messages[assistant_source_index]
    tool_calls = cast(Sequence[Mapping[str, Any]], assistant.get("tool_calls") or ())
    if len(tool_calls) != expected_tool_calls:
        raise ValueError("Expected tool-call metadata to match rendered tool-call spans.")

    responses: list[Mapping[str, Any]] = []
    cursor = assistant_source_index + 1
    while cursor < len(messages) and messages[cursor].get("role") == "tool":
        responses.append(messages[cursor])
        cursor += 1

    by_id = {
        str(response.get("tool_call_id")): response
        for response in responses
        if response.get("tool_call_id") is not None
    }
    flags: list[bool] = []
    for call_index, call in enumerate(tool_calls):
        call_id = call.get("id")
        response = by_id.get(str(call_id)) if call_id is not None else None
        if response is None and call_index < len(responses):
            response = responses[call_index]
        flags.append(response is not None and tool_response_is_error(response))
    return flags


FORMAT_MARKERS = (
    "<reasoning>",
    "</reasoning>",
    "<answer>",
    "</answer>",
)


def _format_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    *,
    assistant_span: tuple[int, int],
) -> list[tuple[int, int]]:
    span_start, span_end = assistant_span
    spans: list[tuple[int, int]] = []

    for marker in FORMAT_MARKERS:
        marker_ids = _encoded_ids(tokenizer, marker)
        cursor = span_start
        while (
            start := _find_token_subsequence(
                input_ids,
                marker_ids,
                start=cursor,
                end=span_end,
            )
        ) is not None:
            end = start + len(marker_ids)
            spans.append((start, end))
            cursor = end

    return spans


def _tool_format_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    *,
    assistant_span: tuple[int, int],
    message: Mapping[str, Any],
) -> list[tuple[int, int]]:
    """Locate the native Qwen tool delimiters rendered from structured calls."""
    tool_calls = cast(Sequence[Mapping[str, Any]], message.get("tool_calls") or ())
    if not tool_calls:
        return []

    markers = {"<tool_call>", "</tool_call>", "</function>", "</parameter>"}
    for tool_call in tool_calls:
        function = cast(Mapping[str, Any], tool_call.get("function") or {})
        name = function.get("name")
        if isinstance(name, str):
            markers.add(f"<function={name}>")
        arguments = function.get("arguments")
        if isinstance(arguments, Mapping):
            markers.update(f"<parameter={key}>" for key in arguments)

    span_start, span_end = assistant_span
    spans: list[tuple[int, int]] = []
    for marker in markers:
        marker_ids = _encoded_ids(tokenizer, marker)
        cursor = span_start
        while (start := _find_token_subsequence(input_ids, marker_ids, start=cursor, end=span_end)) is not None:
            end = start + len(marker_ids)
            spans.append((start, end))
            cursor = end
    return spans


def _sql_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    *,
    assistant_span: tuple[int, int],
    content: str,
) -> list[tuple[int, int]]:
    expected_blocks = len(_SQL_BLOCK.findall(content))
    span_start, span_end = assistant_span
    opening = _encoded_ids(tokenizer, "```sql")
    closing = _encoded_ids(tokenizer, "```")
    spans: list[tuple[int, int]] = []
    cursor = span_start
    while (sql_start := _find_token_subsequence(input_ids, opening, start=cursor, end=span_end)) is not None:
        closing_start = _find_token_subsequence(
            input_ids,
            closing,
            start=sql_start + len(opening),
            end=span_end,
        )
        if closing_start is None:
            raise ValueError("Could not locate the closing fence for an assistant SQL block.")
        sql_end = closing_start + len(closing)
        spans.append((sql_start, sql_end))
        cursor = sql_end
    if len(spans) != expected_blocks:
        raise ValueError(
            f"Rendered assistant message contains {len(spans)} SQL spans, but source content has "
            f"{expected_blocks} fenced SQL blocks."
        )
    return spans


def assistant_loss_weights(
    tokenizer: Any,
    input_ids: Sequence[int],
    labels: Sequence[int],
    assistant_spans: Sequence[tuple[int, int]],
    *,
    messages: Sequence[Mapping[str, Any]],
    weights: SftLossWeights,
    require_final_answer: bool = True,
) -> list[float]:
    """Assign separate weights to reasoning, tool decisions, and final SQL."""
    weights.validate()
    assistant_source_indices = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
    assistant_messages = [messages[index] for index in assistant_source_indices]
    if len(assistant_messages) != len(assistant_spans):
        raise ValueError(
            f"Rendered conversation has {len(assistant_spans)} assistant spans, but source has "
            f"{len(assistant_messages)} assistant messages."
        )

    token_weights = [0.0] * len(labels)
    for message_index, (source_index, message, (span_start, span_end)) in enumerate(
        zip(assistant_source_indices, assistant_messages, assistant_spans)
    ):
        is_terminal_answer = require_final_answer and message_index == len(assistant_messages) - 1
        default_weight = weights.final_reasoning if is_terminal_answer else weights.intermediate_reasoning
        for token_index in range(span_start, span_end):
            if labels[token_index] != IGNORE_INDEX:
                token_weights[token_index] = default_weight

        tool_call_spans = _tool_call_token_spans(
            tokenizer,
            input_ids,
            assistant_span=(span_start, span_end),
        )
        expected_tool_calls = len(cast(Sequence[Any], message.get("tool_calls") or ()))
        if len(tool_call_spans) != expected_tool_calls:
            raise ValueError(
                f"Rendered assistant message contains {len(tool_call_spans)} tool-call spans, but source has "
                f"{expected_tool_calls} tool calls."
            )
        failed_tool_calls = _tool_call_error_flags(
            messages,
            assistant_source_index=source_index,
            expected_tool_calls=expected_tool_calls,
        )
        for tool_index, (tool_start, tool_end) in enumerate(tool_call_spans):
            tool_weight = weights.failed_tool_call if failed_tool_calls[tool_index] else weights.tool_call
            for token_index in range(tool_start, tool_end):
                if labels[token_index] != IGNORE_INDEX:
                    token_weights[token_index] = tool_weight

        content = cast(str, message.get("content") or "")
        for sql_start, sql_end in _sql_token_spans(
            tokenizer,
            input_ids,
            assistant_span=(span_start, span_end),
            content=content,
        ):
            sql_weight = weights.resolved_sql_weight(terminal=is_terminal_answer)
            for token_index in range(sql_start, sql_end):
                if labels[token_index] != IGNORE_INDEX:
                    token_weights[token_index] = sql_weight

        for format_start, format_end in _format_token_spans(
            tokenizer,
            input_ids,
            assistant_span=(span_start, span_end),
        ):
            for token_index in range(format_start, format_end):
                if labels[token_index] != IGNORE_INDEX:
                    token_weights[token_index] = weights.format

        for format_start, format_end in _tool_format_token_spans(
            tokenizer,
            input_ids,
            assistant_span=(span_start, span_end),
            message=message,
        ):
            for token_index in range(format_start, format_end):
                if labels[token_index] != IGNORE_INDEX:
                    token_weights[token_index] = weights.resolved_tool_format_weight()

        if message_index == len(assistant_messages) - 1:
            terminal_token_index = span_end - 1
            if labels[terminal_token_index] != IGNORE_INDEX:
                token_weights[terminal_token_index] = weights.format

    if require_final_answer:
        final_message = assistant_messages[-1]
        final_content = cast(str, final_message.get("content") or "")
        final_answer_content = final_content.rsplit("<answer>", maxsplit=1)[-1]
        final_answer_sql_blocks = len(_SQL_BLOCK.findall(final_answer_content))
        if final_answer_sql_blocks != 1:
            raise ValueError(
                f"Expected exactly one final ```sql block inside <answer>, found {final_answer_sql_blocks}."
            )

    return token_weights


def tokenize_sft_example(
    tokenizer: Any,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    loss_weight_config: SftLossWeights | None = None,
    supervise_only_final: bool = False,
    require_final_answer: bool = True,
    terminal_assistant_loss_weight: float | None = None,
) -> dict[str, list[int] | list[float]]:
    """Render one trajectory and create explicit assistant-only SFT labels."""
    if example_loss_weight <= 0:
        raise ValueError(f"example_loss_weight must be positive, got {example_loss_weight}.")
    if loss_weight_config is not None and terminal_assistant_loss_weight is not None:
        raise ValueError("Specify loss_weight_config or terminal_assistant_loss_weight, not both.")
    if terminal_assistant_loss_weight is not None:
        loss_weight_config = SftLossWeights(
            final_reasoning=terminal_assistant_loss_weight,
            sql=terminal_assistant_loss_weight,
        )
    loss_weight_config = loss_weight_config or SftLossWeights()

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
    if supervise_only_final:
        for span_start, span_end in assistant_spans[:-1]:
            labels[span_start:span_end] = [IGNORE_INDEX] * (span_end - span_start)
    loss_weights = assistant_loss_weights(
        tokenizer,
        input_ids,
        labels,
        assistant_spans,
        messages=messages,
        weights=loss_weight_config,
        require_final_answer=require_final_answer,
    )

    expected_messages = 1 if supervise_only_final else sum(message.get("role") == "assistant" for message in messages)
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
