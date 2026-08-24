from __future__ import annotations

import argparse
import copy
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import median
from typing import Any

from langchain_core.messages import convert_to_openai_messages

from sqlslm import models
from sqlslm.bird import datasets, db_metadata, paths
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.sft import IGNORE_INDEX, render_sft_system_prompt, tokenize_sft_example
from sqlslm.methods.tools import AgentToolkit, GetColumnInfoTool, RunSQLTool, SearchTool

from .schemas import StepResults
from .shared import (
    assemble_final_trace,
    assistant_markup_tag_names,
    blacklisted_assistant_markup_tags,
    strip_blacklisted_assistant_markup,
    trace_path,
)

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZER = "qwen/Qwen3.5-9B"
# Backwards-compatible name for callers that imported the assembly constant.
RE_SQL_BLOCK = re.compile(r"```sql\s+(.*?)\s*```", re.DOTALL | re.IGNORECASE)
RE_SQL_FENCE = re.compile(r"```sql\b", re.IGNORECASE)
RE_OBJECTIVE_TRANSITION = re.compile(
    r"\n\s*\n(?=(?:Objective\s+\d+/\d+:|(?:New\s+)?Objective:|For the current objective\b))",
    re.IGNORECASE,
)
RE_REASONING_BLOCK = re.compile(r"(<reasoning\b[^>]*>)(.*?)(</reasoning>)", re.DOTALL | re.IGNORECASE)
SYNTHESIS_ONLY_TOOL_NAMES = frozenset({"note", "note_columns", "submit", "submit_sql"})
SYNTHESIS_ONLY_TOOL_NAME_RE = re.compile(r"\b(?:note_columns|submit_sql)\b", re.IGNORECASE)
SYNTHESIS_ONLY_TAG_RE = re.compile(r"</?(?:note|submit)\b", re.IGNORECASE)
NATIVE_TOOL_PROTOCOL_TAG_RE = re.compile(
    r"</?(?:tool_call|function|parameter)\b[^>]*>",
    re.IGNORECASE,
)
PARAGRAPH_SEPARATOR_RE = re.compile(r"(\n[ \t]*\n+)")
REASONING_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n+")
REVIEW_HEADING_RE = re.compile(r"^\W*\bReview\b\W*:\s*$", re.IGNORECASE)
REVIEW_POINT_FOUR_RE = re.compile(r"^(?P<indent>[ \t]*)4\.\s+")
REVIEW_EXTRA_NUMBERED_RE = re.compile(r"^(?P<indent>[ \t]*)(?:[5-9]|[1-9]\d+)\.\s+(?P<body>.+)$")
REVIEW_ADDITIONAL_CHECK_RE = re.compile(
    r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Additional checks?(?:\*\*)?\s*:\s*(?P<body>.*)$",
    re.IGNORECASE,
)


def _percentile(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, int(percentile * len(ordered) + 0.999999) - 1)
    return ordered[index]


def _normalized_sql(sql: str) -> str:
    return " ".join(sql.split())


def _normalize_reasoning_whitespace(messages: list[dict[str, Any]]) -> None:
    """Canonicalize whitespace inside assistant reasoning blocks only."""

    def normalize_block(match: re.Match[str]) -> str:
        body = "\n".join(line.rstrip() for line in match.group(2).splitlines()).strip()
        body = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", body)
        return f"{match.group(1)}\n{body}\n{match.group(3)}" if body else f"{match.group(1)}\n{match.group(3)}"

    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        message["content"] = RE_REASONING_BLOCK.sub(normalize_block, content)


def _close_unterminated_sql_fences(messages: list[dict[str, Any]], *, question_id: str) -> int:
    """Repair a SQL summary whose closing fence was lost at a stage transition."""
    repaired = 0
    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        opening_count = len(RE_SQL_FENCE.findall(content))
        complete_count = len(RE_SQL_BLOCK.findall(content))
        if opening_count == complete_count:
            continue
        if opening_count != 1 or complete_count != 0:
            raise ValueError(
                f"Cannot safely repair malformed assistant SQL fences for {question_id}: "
                f"{opening_count} opening, {complete_count} complete."
            )
        opening = RE_SQL_FENCE.search(content)
        assert opening is not None
        transition = RE_OBJECTIVE_TRANSITION.search(content, opening.end())
        if transition is None:
            raise ValueError(f"Unterminated assistant SQL fence has no objective transition for {question_id}.")
        content = content[: transition.start()] + "\n```" + content[transition.start() :]
        if len(RE_SQL_BLOCK.findall(content)) != 1:
            raise ValueError(f"Failed to repair assistant SQL fence for {question_id}.")
        message["content"] = content
        repaired += 1
    return repaired


def _tool_call_parts(tool_call: dict[str, Any]) -> tuple[str | None, dict[str, Any], str | None]:
    function = tool_call.get("function", tool_call)
    if not isinstance(function, dict):
        return None, {}, None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        arguments = {}
    return function.get("name"), arguments, tool_call.get("id")


def _tool_pair_signature(assistant: dict[str, Any], observation: dict[str, Any]) -> tuple[str, str, str] | None:
    """Identify a repeated execution independently of its surrounding reasoning."""
    tool_calls = assistant.get("tool_calls") or []
    if len(tool_calls) != 1 or observation.get("role") != "tool":
        return None
    name, arguments, call_id = _tool_call_parts(tool_calls[0])
    if not isinstance(name, str) or observation.get("tool_call_id") != call_id:
        return None

    normalized_arguments = copy.deepcopy(arguments)
    if name == "run_sql" and isinstance(sql := normalized_arguments.get("sql"), str):
        normalized_arguments["sql"] = _normalized_sql(sql)
    content = observation.get("content")
    if not isinstance(content, str):
        return None
    return name, json.dumps(normalized_arguments, sort_keys=True, ensure_ascii=False), content.strip()


def _reasoning_body(content: str) -> str | None:
    match = RE_REASONING_BLOCK.search(content)
    return match.group(2).strip() if match else None


def _merge_assistant_reasoning(earlier: dict[str, Any], later: dict[str, Any]) -> bool:
    """Move reasoning around a removed redundant tool call into its continuation."""
    earlier_content = earlier.get("content")
    later_content = later.get("content")
    if not isinstance(earlier_content, str) or not isinstance(later_content, str):
        return False
    earlier_body = _reasoning_body(earlier_content)
    later_match = RE_REASONING_BLOCK.search(later_content)
    if not earlier_body or later_match is None:
        return False

    later_body = later_match.group(2).strip()
    merged_body = f"{earlier_body}\n\n{later_body}" if later_body else earlier_body
    later["content"] = (
        later_content[: later_match.start()]
        + f"{later_match.group(1)}\n{merged_body}\n{later_match.group(3)}"
        + later_content[later_match.end() :]
    )
    return True


def _remove_redundant_tool_pairs(messages: list[dict[str, Any]]) -> int:
    """Remove repeated identical tool executions while retaining all reasoning."""
    seen: set[tuple[str, str, str]] = set()
    removed = 0
    index = 0
    while index + 1 < len(messages):
        assistant = messages[index]
        observation = messages[index + 1]
        if assistant.get("role") != "assistant":
            index += 1
            continue
        signature = _tool_pair_signature(assistant, observation)
        if signature is None:
            index += 1
            continue
        if signature not in seen:
            seen.add(signature)
            index += 2
            continue
        if index + 2 >= len(messages) or messages[index + 2].get("role") != "assistant":
            index += 2
            continue
        if not _merge_assistant_reasoning(assistant, messages[index + 2]):
            index += 2
            continue

        del messages[index : index + 2]
        removed += 1
    return removed


def _normalize_reasoning_paragraph(paragraph: str) -> str:
    return " ".join(paragraph.casefold().split())


def _remove_repeated_reasoning_paragraphs(messages: list[dict[str, Any]], *, minimum_chars: int = 80) -> int:
    """Remove only exact repeated prose, preserving terminal recap and tool rationale."""
    assistant_indices = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
    if not assistant_indices:
        return 0
    terminal_index = assistant_indices[-1]
    seen_intermediate: set[str] = set()
    removed = 0

    for index in assistant_indices:
        message = messages[index]
        content = message.get("content")
        if not isinstance(content, str):
            continue

        def clean_block(match: re.Match[str]) -> str:
            nonlocal removed
            if "```" in match.group(2):
                return match.group(0)
            removed_in_block = 0
            paragraphs = REASONING_PARAGRAPH_BREAK_RE.split(match.group(2).strip())
            local_seen: set[str] = set()
            kept: list[str] = []
            for paragraph in paragraphs:
                normalized = _normalize_reasoning_paragraph(paragraph)
                eligible = len(normalized) >= minimum_chars
                repeated_locally = eligible and normalized in local_seen
                repeated_earlier = eligible and index != terminal_index and normalized in seen_intermediate
                if repeated_locally or repeated_earlier:
                    removed_in_block += 1
                    continue
                kept.append(paragraph.strip())
                if eligible:
                    local_seen.add(normalized)
                    if index != terminal_index:
                        seen_intermediate.add(normalized)

            body = "\n\n".join(part for part in kept if part)
            if not body and message.get("tool_calls"):
                return match.group(0)
            removed += removed_in_block
            return f"{match.group(1)}\n{body}\n{match.group(3)}"

        message["content"] = RE_REASONING_BLOCK.sub(clean_block, content)

    return removed


def _fold_extra_review_items_into_point_four(messages: list[dict[str, Any]]) -> int:
    """Keep generated review blocks at four top-level points.

    Historical prompts and occasional teacher completions place ``Additional
    check`` prompts after the canonical fourth item. Teachers may preserve
    those as standalone bullets or renumber them as points 5, 6, and so on. In
    assembled SFT data, make those checks sub-bullets of point 4 instead.
    """
    folded = 0

    def clean_block(match: re.Match[str]) -> str:
        nonlocal folded
        lines = match.group(2).splitlines()
        in_review = False
        point_four_indent: str | None = None

        for index, line in enumerate(lines):
            if REVIEW_HEADING_RE.fullmatch(line):
                in_review = True
                point_four_indent = None
                continue
            if not in_review:
                continue

            if point_four_match := REVIEW_POINT_FOUR_RE.match(line):
                point_four_indent = point_four_match.group("indent")
                continue
            if point_four_indent is None:
                continue

            additional_match = REVIEW_ADDITIONAL_CHECK_RE.match(line)
            numbered_match = REVIEW_EXTRA_NUMBERED_RE.match(line)
            if additional_match is not None:
                body = additional_match.group("body").strip()
            elif numbered_match is not None and len(numbered_match.group("indent")) <= len(point_four_indent):
                body = numbered_match.group("body").strip()
                body = re.sub(
                    r"^(?:\*\*)?Additional checks?(?:\*\*)?\s*:\s*",
                    "",
                    body,
                    flags=re.IGNORECASE,
                )
            else:
                continue

            lines[index] = f"{point_four_indent}   - {body}" if body else f"{point_four_indent}   -"
            folded += 1

        body = "\n".join(lines)
        return f"{match.group(1)}{body}{match.group(3)}"

    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        message["content"] = RE_REASONING_BLOCK.sub(clean_block, content)

    return folded


def _remove_synthesis_only_tool_language(messages: list[dict[str, Any]]) -> None:
    """Drop paragraphs that expose internal terminal tool names to SFT labels.

    Exact identifiers are safe to remove globally; ordinary words such as
    "submit" may describe giving an answer or a database-domain action and are
    deliberately retained.
    """

    def strip_paragraphs(text: str) -> str:
        parts = PARAGRAPH_SEPARATOR_RE.split(text)
        kept = [
            part
            for part in parts
            if PARAGRAPH_SEPARATOR_RE.fullmatch(part) or not SYNTHESIS_ONLY_TOOL_NAME_RE.search(part)
        ]
        return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", "".join(kept)).strip()

    def clean_reasoning(match: re.Match[str]) -> str:
        if not SYNTHESIS_ONLY_TOOL_NAME_RE.search(match.group(2)):
            return match.group(0)
        body = strip_paragraphs(match.group(2))
        return f"{match.group(1)}\n{body}\n{match.group(3)}" if body else f"{match.group(1)}\n{match.group(3)}"

    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        cleaned = RE_REASONING_BLOCK.sub(clean_reasoning, content)
        if SYNTHESIS_ONLY_TOOL_NAME_RE.search(cleaned):
            cleaned = strip_paragraphs(cleaned)
        message["content"] = cleaned


def _remove_native_tool_protocol_tags(messages: list[dict[str, Any]]) -> None:
    """Keep native tool serialization exclusively in structured ``tool_calls``.

    Some synthesis responses contain orphaned Qwen tool-protocol tags inside
    their reasoning content even though the actual call is also represented by
    the message's structured ``tool_calls`` field. Leaving those tags in the
    SFT label teaches the model to emit malformed tool calls as plain text.
    """
    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        cleaned = NATIVE_TOOL_PROTOCOL_TAG_RE.sub("", content)
        message["content"] = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", cleaned).strip()


def _remove_blacklisted_assistant_markup(messages: list[dict[str, Any]]) -> None:
    """Strip known provider/meta tags while preserving HTML, placeholders, and comparisons."""
    for message in messages:
        if message.get("role") != "assistant" or not isinstance(content := message.get("content"), str):
            continue
        message["content"] = strip_blacklisted_assistant_markup(content)


def _validate_no_synthesis_protocol(messages: list[dict[str, Any]], *, question_id: str) -> None:
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if (
            role == "assistant"
            and isinstance(content, str)
            and (SYNTHESIS_ONLY_TOOL_NAME_RE.search(content) or SYNTHESIS_ONLY_TAG_RE.search(content))
        ):
            raise ValueError(f"Synthesis-only protocol language survived assembly for {question_id}.")

        if role == "assistant" and isinstance(content, str) and NATIVE_TOOL_PROTOCOL_TAG_RE.search(content):
            raise ValueError(f"Native tool protocol markup survived assembly for {question_id}.")

        if role == "assistant" and isinstance(content, str) and (tags := blacklisted_assistant_markup_tags(content)):
            raise ValueError(f"Blacklisted assistant markup survived assembly for {question_id}: {sorted(tags)}.")

        if role == "tool" and message.get("name") in SYNTHESIS_ONLY_TOOL_NAMES:
            raise ValueError(f"Synthesis-only tool response survived assembly for {question_id}.")

        for tool_call in message.get("tool_calls", []):
            function = tool_call.get("function", tool_call)
            if isinstance(function, dict) and function.get("name") in SYNTHESIS_ONLY_TOOL_NAMES:
                raise ValueError(f"Synthesis-only tool call survived assembly for {question_id}.")


def _feature_flags(results: StepResults, synthesis_dir: Path) -> tuple[bool, bool]:
    """Recover feature settings, including legacy batches that encode them in the directory name."""
    output_name = synthesis_dir.name
    enable_schema_tools = results.enable_schema_tools and "_no_schema_tools" not in output_name
    enable_run_sql = results.enable_run_sql and "_no_run_sql" not in output_name
    return enable_schema_tools, enable_run_sql


_USER_PROMPT_TEMPLATE = """\
Database Engine: SQLite

Database Schema:
{schema_info}

Question:
{question}
{evidence}
Think step by step.
"""


def _canonical_user_prompt(
    *,
    results: StepResults,
    example: models.ExampleEntry,
    db_infos: models.DatabaseInfos,
    synthesis_dir: Path,
) -> str:
    """Render the SFT user prompt from trace metadata, never a generated stage prompt."""
    enable_schema_tools, _ = _feature_flags(results, synthesis_dir)
    db_info = db_infos.databases[example.db_id]
    render_schema = get_basic_schema_info if enable_schema_tools else get_detailed_schema_info

    schema_info = render_schema(db_info)
    evidence = ""
    if results.includes_evidence and example.evidence:
        evidence = f"\nEvidence:\n{example.evidence.strip()}\n"

    return _USER_PROMPT_TEMPLATE.format(
        schema_info=schema_info,
        question=example.question.strip(),
        evidence=evidence,
    ).strip()


def _set_canonical_user_prompt(
    messages: list[dict[str, Any]],
    *,
    results: StepResults,
    example: models.ExampleEntry,
    db_infos: models.DatabaseInfos,
    synthesis_dir: Path,
) -> None:
    if not messages or messages[0].get("role") != "user":
        raise ValueError("Expected the assembled trajectory to begin with a user prompt.")
    messages[0]["content"] = _canonical_user_prompt(
        results=results,
        example=example,
        db_infos=db_infos,
        synthesis_dir=synthesis_dir,
    )


def _load_examples_by_question_id() -> dict[str, models.ExampleEntry]:
    examples = models.ExampleEntry.load_all(paths.DEFAULT_MERGED_POLISHED_TRAIN_PATH)
    return {example.question_id: example for example in examples}


def _remove_redundant_final_sql_block(messages: list[dict[str, Any]], *, final_sql: str) -> None:
    """Remove final SQL duplicated in final reasoning using the trace's structured final SQL."""
    if not messages or messages[-1].get("role") != "assistant":
        return

    content = messages[-1].get("content")
    if not isinstance(content, str):
        return

    reasoning_end = content.rfind("</reasoning>")
    if reasoning_end < 0:
        return

    reasoning = content[:reasoning_end]
    normalized_final_sql = _normalized_sql(final_sql)
    for sql_match in reversed(list(RE_SQL_BLOCK.finditer(reasoning))):
        if _normalized_sql(sql_match.group(1)) != normalized_final_sql:
            continue

        content = content[: sql_match.start()] + content[sql_match.end() :]
        messages[-1]["content"] = re.sub(r"\n{3,}", "\n\n", content).strip()
        return


def _load_accepted_question_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Batch outcome manifest does not exist: {manifest_path}")

    accepted_ids: set[str] = set()
    for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue

        row = json.loads(line)
        question_id = row.get("question_id")
        if not isinstance(question_id, str):
            raise ValueError(f"Invalid manifest entry at {manifest_path}:{line_number}: missing string question_id.")
        if row.get("status") == "accepted":
            accepted_ids.add(question_id)

    return accepted_ids


def _prepend_system_prompt(messages: list[dict[str, Any]], *, tools: list[dict[str, Any]]) -> None:
    tool_names = [tool["function"]["name"] for tool in tools]
    messages.insert(0, {"role": "system", "content": render_sft_system_prompt(tools=tool_names)})


def _normalize_tool_call_arguments(messages: list[dict[str, Any]]) -> None:
    """Convert OpenAI's serialized arguments into the Qwen chat template's mappings."""
    for message in messages:
        for tool_call in message.get("tool_calls", []):
            function = tool_call.get("function")
            if not isinstance(function, dict) or not isinstance(arguments := function.get("arguments"), str):
                continue

            parsed_arguments = json.loads(arguments)
            if not isinstance(parsed_arguments, dict):
                raise ValueError("Tool call arguments must decode to a JSON object.")
            function["arguments"] = parsed_arguments


def _tool_schemas(*, enable_schema_tools: bool, enable_run_sql: bool) -> list[dict[str, Any]]:
    tool_types = []
    if enable_schema_tools:
        tool_types.extend([SearchTool, GetColumnInfoTool])
    if enable_run_sql:
        tool_types.append(RunSQLTool)

    return [tool.schema for tool in AgentToolkit(tool_types).get_simple_tools()]


def _assemble_rows(
    *,
    accepted_question_ids: Iterable[str],
    synthesis_dir: Path,
    tokenizer: Any,
    tokenizer_name: str,
    examples_by_question_id: Mapping[str, models.ExampleEntry],
    db_infos: models.DatabaseInfos,
) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    missing_trace_ids: list[str] = []
    tool_schemas_by_config: dict[tuple[bool, bool], list[dict[str, Any]]] = {}
    cleanup_counts = {
        "extra_review_items_folded": 0,
        "redundant_tool_pairs_removed": 0,
        "repeated_reasoning_paragraphs_removed": 0,
        "unterminated_sql_fences_repaired": 0,
    }

    for question_id in sorted(accepted_question_ids, key=lambda qid: int(qid.rpartition("/")[-1])):
        path = trace_path(question_id, synthesis_dir)
        if not path.exists():
            missing_trace_ids.append(question_id)
            continue

        results = StepResults.model_validate_json(path.read_text(encoding="utf-8"))
        try:
            example = examples_by_question_id[question_id]
        except KeyError as exc:
            raise ValueError(f"No source example found for accepted trace {question_id}.") from exc

        messages = convert_to_openai_messages(assemble_final_trace(results), text_format="string")
        assert isinstance(messages, list)
        _set_canonical_user_prompt(
            messages,
            results=results,
            example=example,
            db_infos=db_infos,
            synthesis_dir=synthesis_dir,
        )
        _normalize_reasoning_whitespace(messages)
        _remove_synthesis_only_tool_language(messages)
        _remove_native_tool_protocol_tags(messages)
        _remove_blacklisted_assistant_markup(messages)
        assert results.step_results[-1].sql_trace is not None
        cleanup_counts["unterminated_sql_fences_repaired"] += _close_unterminated_sql_fences(
            messages,
            question_id=question_id,
        )
        _remove_redundant_final_sql_block(messages, final_sql=results.step_results[-1].sql_trace.final_sql)
        _normalize_tool_call_arguments(messages)
        cleanup_counts["redundant_tool_pairs_removed"] += _remove_redundant_tool_pairs(messages)
        cleanup_counts["repeated_reasoning_paragraphs_removed"] += _remove_repeated_reasoning_paragraphs(messages)
        cleanup_counts["extra_review_items_folded"] += _fold_extra_review_items_into_point_four(messages)
        _normalize_reasoning_whitespace(messages)
        _validate_no_synthesis_protocol(messages, question_id=question_id)

        feature_flags = _feature_flags(results, synthesis_dir)
        if feature_flags not in tool_schemas_by_config:
            tool_schemas_by_config[feature_flags] = _tool_schemas(
                enable_schema_tools=feature_flags[0], enable_run_sql=feature_flags[1]
            )
        tools = tool_schemas_by_config[feature_flags]
        _prepend_system_prompt(messages, tools=tools)

        tokenized = tokenize_sft_example(tokenizer, messages=messages, tools=tools)
        rows.append(
            {
                "question_id": question_id,
                "messages": messages,
                "tools": tools,
                "token_count": len(tokenized["input_ids"]),
                "assistant_token_count": sum(label != IGNORE_INDEX for label in tokenized["labels"]),
                "tokenizer": tokenizer_name,
                "message_format": "qwen3_5_chat_template",
            }
        )

    return rows, missing_trace_ids, cleanup_counts


def assemble_fine_tuning_dataset(
    *,
    synthesis_dir: Path,
    manifest_path: Path,
    output_path: Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> Path:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Token counting requires transformers. Install the project's `local` dependency group."
        ) from exc

    accepted_question_ids = _load_accepted_question_ids(manifest_path)
    examples_by_question_id = _load_examples_by_question_id()
    db_infos = db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    rows, missing_trace_ids, cleanup_counts = _assemble_rows(
        accepted_question_ids=accepted_question_ids,
        synthesis_dir=synthesis_dir,
        tokenizer=tokenizer,
        tokenizer_name=tokenizer_name,
        examples_by_question_id=examples_by_question_id,
        db_infos=db_infos,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    token_counts = [row["token_count"] for row in rows]
    assistant_token_counts = [row["assistant_token_count"] for row in rows]
    assistant_markup_tags = Counter(
        tag
        for row in rows
        for message in row["messages"]
        if message.get("role") == "assistant" and isinstance(message.get("content"), str)
        for tag in assistant_markup_tag_names(message["content"])
    )
    tool_names = sorted({tool["function"]["name"] for row in rows for tool in row["tools"]})
    summary = {
        "accepted_outcomes": len(accepted_question_ids),
        "exported_trajectories": len(rows),
        "missing_trace_ids": missing_trace_ids,
        **cleanup_counts,
        "assistant_markup_tags": dict(sorted(assistant_markup_tags.items())),
        "tokenizer": tokenizer_name,
        "tools": tool_names,
        "total_tokens": sum(token_counts),
        "total_assistant_tokens": sum(assistant_token_counts),
        "median_tokens": median(token_counts) if token_counts else 0,
        "p90_tokens": _percentile(token_counts, 0.90),
        "p95_tokens": _percentile(token_counts, 0.95),
        "p99_tokens": _percentile(token_counts, 0.99),
        "max_tokens": max(token_counts, default=0),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Exported %d accepted trajectories (%d tokens) to %s",
        len(rows),
        summary["total_tokens"],
        output_path,
    )
    if missing_trace_ids:
        logger.warning("Skipped %d accepted manifest rows without trace files", len(missing_trace_ids))

    return output_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble accepted synthesis traces into a token-counted fine-tuning JSONL."
    )
    parser.add_argument(
        "--synthesis-dir",
        type=Path,
        default=Path("./synthesis/batch_outputs"),
        help="Directory containing trace_*.json files and batch_outcomes.jsonl.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Batch outcome manifest. Defaults to <synthesis-dir>/batch_outcomes.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path. Defaults to <synthesis-dir>/fine_tuning_traces.jsonl.",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help="Hugging Face tokenizer used with its chat template for token counts.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    synthesis_dir = args.synthesis_dir.resolve()
    manifest_path = args.manifest.resolve() if args.manifest else synthesis_dir / "batch_outcomes.jsonl"
    output_path = args.output.resolve() if args.output else synthesis_dir / "fine_tuning_traces.jsonl"
    assemble_fine_tuning_dataset(
        synthesis_dir=synthesis_dir,
        manifest_path=manifest_path,
        output_path=output_path,
        tokenizer_name=args.tokenizer,
    )


if __name__ == "__main__":
    main()
