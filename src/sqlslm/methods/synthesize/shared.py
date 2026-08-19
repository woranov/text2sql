from __future__ import annotations

import json
import logging
import re
import warnings
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast, override

import dotenv
import yaml
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents import AgentState
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ToolCallRequest,
    wrap_tool_call,
)
from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langgraph.runtime import Runtime
from langgraph.types import Command
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.optimizer import OptimizerFn

from sqlslm import models, optimize_sql
from sqlslm.bird import datasets, db_metadata, paths
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.state import CustomStateLangchain as CustomState
from sqlslm.methods.synthesize.semantic_contracts import patch_plans
from sqlslm.methods.tools import LLMInputError

from .decomposition import QueryPlan
from .schemas import Environment, LinkingTrace, MiddlewareContext, ResultsSummary, SqlTrace, StepResults

dotenv.load_dotenv()

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic.*")

logger = logging.getLogger(__name__)


ASSISTANT_MARKUP_TAG_RE = re.compile(
    r"<(?P<closing>/)?(?P<name>[A-Za-z][A-Za-z0-9:_-]*)(?:\s+[^<>]*?)?\s*/?>",
    re.IGNORECASE,
)
INTERNAL_REASONING_BLOCK_RE = re.compile(
    r"<(?:think|thinking)(?:\s+[^<>]*?)?>.*?</(?:think|thinking)\s*>",
    re.IGNORECASE | re.DOTALL,
)
BLACKLISTED_ASSISTANT_MARKUP_TAGS = frozenset(
    {
        "context_hint",
        "function",
        "note",
        "overrule",
        "parameter",
        "proceed",
        "reasoning_process",
        "review_block",
        "submit",
        "think",
        "thinking",
        "tool_call",
    }
)


def assistant_markup_tag_names(text: str) -> list[str]:
    """Return syntactically tag-like names without treating ``x < value`` as markup."""
    return [match.group("name").casefold() for match in ASSISTANT_MARKUP_TAG_RE.finditer(text)]


def blacklisted_assistant_markup_tags(text: str) -> set[str]:
    return set(assistant_markup_tag_names(text)) & BLACKLISTED_ASSISTANT_MARKUP_TAGS


def strip_blacklisted_assistant_markup(text: str) -> str:
    """Remove known provider/synthesis markup while preserving useful visible content.

    Complete Qwen internal-reasoning blocks contain private meta-reasoning and are
    discarded. Other blacklisted wrappers lose only their tags, preserving their
    visible content. HTML, SQL placeholders, and comparisons remain untouched.
    """

    def replace(match: re.Match[str]) -> str:
        return "" if match.group("name").casefold() in BLACKLISTED_ASSISTANT_MARKUP_TAGS else match.group(0)

    without_internal_reasoning = INTERNAL_REASONING_BLOCK_RE.sub("", text)
    return ASSISTANT_MARKUP_TAG_RE.sub(replace, without_internal_reasoning)


TEMP_WARNING_PREFIX = "__warning__"


def TEMP_WARNING_MAKE(s: str) -> str:
    return f"{TEMP_WARNING_PREFIX}{s}"


def TEMP_WARNING_CHECK(msg: AnyMessage) -> bool:
    return (msg.name or "").startswith(TEMP_WARNING_PREFIX)


CLEANUP_RE = re.compile(
    r"""
      # 1. Match opening tag, PLUS optional (non-greedy inner text and closing tag)
      <(?:note|proceed|overrule|submit)\b[^>]*>(?:[\s\S]*?</(?:note|proceed|overrule|submit)>)?

      # 2. Catch any orphaned/stray closing tags
    | </(?:note|proceed|overrule|submit)>

      # 3. Clean up natural language leaks (stops at end of sentence or line)
      # Using \s+ because literal spaces are ignored by re.VERBOSE
    | \s*\b(?:let\s+me|i\s+will)[^\.\n]*(?:note|proceed|overrule|submit)\b[^\.\n]*\.?
    | \s*\bi\s+am\s+confident\s+this\s+is\s+the\s+complete\s+set\s+of\s+columns[^\.\n]*\.?

      # 4. Clean up bad repetition of system instructions ("[continued reasoning]")
    | \s*\[continued\s+reasoning.*?\]\n?
    | \s*\[review.*?\]\n?
    | \s*\[summary.*?\]\n?
    | \s*\[confirmation.*?\]\n?
    | \s*\[call.*?\]\n?
    | \s*\[meta.*?\]\n?
    | \s*\[schema.*?\]\n?
    | \s*\[join.*?\]\n?
    | \s*\[enumerated.*?\]\n?
    """,
    re.VERBOSE | re.IGNORECASE,
)


RE_REASONING = re.compile(
    r"<reasoning\b[^>]*>(.*?)(?:</reasoning>|$)",
    re.DOTALL | re.IGNORECASE,
)
RE_WARNING_PREFILL = re.compile(
    r"(?:BEGIN\s+REQUIRED\s+PREFIX\s*(<reasoning\b[^>]*>[\s\S]*?)\s*END\s+REQUIRED\s+PREFIX)"
    r"|(?:```\s*(<reasoning\b[^>]*>.*?</reasoning>)\s*```)",
    re.DOTALL | re.IGNORECASE,
)


def has_nonempty_reasoning(message: AnyMessage) -> bool:
    """Return whether a message contains visible reasoning suitable for SFT."""
    return any(match.group(1).strip() for match in RE_REASONING.finditer(message.text))


def has_tool_call_without_reasoning(results: StepResults) -> bool:
    """Detect tool calls that would teach the model to act without reasoning."""
    for step_result in results.step_results:
        traces: list[SqlTrace | LinkingTrace] = [step_result.linking_trace]
        if step_result.sql_trace is not None:
            traces.append(step_result.sql_trace)
        if any(
            message.type == "ai" and message.tool_calls and not has_nonempty_reasoning(message)
            for trace in traces
            for message in trace.messages
        ):
            return True
    return False


def cleanup_message(text: str, wrap_in_reasoning_tags: bool = True) -> str:
    if not text:
        return ""

    cleaned_text = strip_blacklisted_assistant_markup(CLEANUP_RE.sub("", text))

    # Find all reasoning blocks (robust against malformed/multiple blocks)
    matches = list(RE_REASONING.finditer(cleaned_text))

    if matches:
        # If there are valid reasoning blocks, extract their content and join them
        cleaned_text = "\n\n".join(
            reasoning_content for match in matches if (reasoning_content := match.group(1).strip())
        )

    else:
        # Fallback: strip stray closing tags if no valid opening block exists
        cleaned_text = re.sub(
            r"</reasoning\b[^>]*>",
            "",
            cleaned_text,
            flags=re.IGNORECASE,
        ).strip()

    # Empty assistant messages are useful for direct structured tool calls,
    # but an empty reasoning block is noise and teaches the model to emit one.
    if not cleaned_text.strip():
        return ""

    if wrap_in_reasoning_tags:
        cleaned_text = f"<reasoning>\n{cleaned_text}\n</reasoning>"

    return cleaned_text


def _warning_prefill_raw_content(warning: AnyMessage) -> str | None:
    """Extract the exact prefix a prefill warning asked the model to repeat."""
    match = RE_WARNING_PREFILL.search(warning.text)
    if match is None:
        return None

    return next(group for group in match.groups() if group is not None).strip()


def _warning_prefill_content(warning: AnyMessage) -> str | None:
    """Extract a prefill warning's prefix in the form retained by assembly."""
    raw_prefill = _warning_prefill_raw_content(warning)
    if raw_prefill is None:
        return None

    return cleanup_message(raw_prefill, wrap_in_reasoning_tags=False)


def _response_requires_prefill(messages: Sequence[AnyMessage]) -> bool:
    """Whether the latest assistant response is initial or an explicit prefill retry."""
    if len(messages) == 2:
        return True

    return len(messages) >= 2 and messages[-2].type == "human" and messages[-2].name == TEMP_WARNING_MAKE("prefill")


def _matches_prefill_check(text: str, check: str | tuple[str, ...]) -> bool:
    """Match a legacy literal prefix or ordered, short protocol markers."""
    candidate = text.strip()
    if isinstance(check, str):
        return candidate.startswith(check.strip())

    if not check or not candidate.startswith(check[0]):
        return False

    cursor = len(check[0])
    for marker in check[1:]:
        position = candidate.find(marker, cursor)
        if position < 0:
            return False
        cursor = position + len(marker)
    return True


def _normalize_reasoning_line(line: str) -> str:
    return " ".join(line.split())


def _strip_repeated_prefill(message: AnyMessage, prefill: str) -> AnyMessage:
    """Remove only the fixed plan/objective prefix from a repeated warning prefill."""
    reasoning = cleanup_message(message.text, wrap_in_reasoning_tags=False)
    prefill_lines = prefill.splitlines()
    reasoning_lines = reasoning.splitlines()

    # Warning-prefill text accumulates the preceding reasoning. Only the initial
    # plan/objective header is synthetic; the remainder belongs to this turn.
    try:
        objective_line = next(
            i for i, line in enumerate(prefill_lines) if _normalize_reasoning_line(line).startswith("Objective:")
        )
    except StopIteration:
        return message
    prefill_lines = prefill_lines[: objective_line + 1]

    common_line_count = 0
    for expected, actual in zip(prefill_lines, reasoning_lines, strict=False):
        if _normalize_reasoning_line(expected) != _normalize_reasoning_line(actual):
            break
        common_line_count += 1

    copied_prefix = "\n".join(reasoning_lines[:common_line_count]).strip()
    if common_line_count != len(prefill_lines) or len(copied_prefix) < 100:
        return message

    remaining = "\n".join(reasoning_lines[common_line_count:]).strip()
    if not remaining:
        return message

    return message.model_copy(update={"content": f"<reasoning>\n{remaining}\n</reasoning>"})


TERMINAL_TOOLS = frozenset({"note_columns", "submit_sql"})


def _tool_call_signature(message: AnyMessage) -> tuple[tuple[str, str], ...] | None:
    """Return a stable signature for an assistant's dispatchable tool calls."""
    if message.type != "ai" or not message.tool_calls:
        return None

    return tuple(
        (
            str(call.get("name", "")),
            json.dumps(call.get("args", {}), sort_keys=True, separators=(",", ":")),
        )
        for call in message.tool_calls
    )


_REVIEW_MARKER_RE = re.compile(
    r"""
    (?imx)
    ^[ \t]*
    (?:\#{1,6}[ \t]*)?       # ### Review
    (?:[*_~`]+[ \t]*)?       # **Review**, __Review__, etc.
    Review
    (?:[ \t]*[*_~`]+)?       # closing markdown
    [ \t]*:?[ \t]*
    (?=\n|$)
    """,
    re.VERBOSE,
)


def _repair_lazy_retry_reasoning_from_review(messages: list[AnyMessage]) -> list[AnyMessage]:
    """
    Repair retries that restart at a Review section instead of repeating the
    reasoning that preceded it.

    This intentionally preserves the raw failure/retry structure. Run it
    BEFORE ``cleanup_trace()``, which can then remove the failed assistant
    attempt and its error tool message.

    Raw:

        AI A:
            <reasoning>
            full reasoning...
            Review:
            review...
            </reasoning>
            submit_sql(...)

        Tool error

        AI B:
            <reasoning>
            **Review**
            review...
            <submit>...</submit>
            </reasoning>
            submit_sql(...)

    After this function:

        AI A
        Tool error
        AI B:
            <reasoning>
            full reasoning...
            **Review**
            review...
            <submit>...</submit>
            </reasoning>

    After ``cleanup_trace()``:

        AI B only, containing the complete repaired reasoning.
    """

    for i, current in enumerate(messages):
        if current.type != "ai":
            continue

        current_review = _REVIEW_MARKER_RE.search(current.text)
        if current_review is None:
            continue

        # The retry must begin substantively at Review. Otherwise it is a
        # normal message that merely happens to contain a Review section.
        before_current_review = current.text[: current_review.start()]
        before_current_review = re.sub(
            r"^\s*<reasoning\b[^>]*>\s*",
            "",
            before_current_review,
            count=1,
            flags=re.IGNORECASE,
        )
        if before_current_review.strip():
            continue

        # Find the AI message responsible for the immediately preceding error.
        # Normally this is AI -> Tool(error) -> AI, but allow intervening
        # warning/tool bookkeeping messages as long as we do not cross another
        # assistant or human turn.
        previous_ai: AIMessage | None = None

        for j in range(i - 1, -1, -1):
            previous = messages[j]

            if previous.type == "human":
                break

            if previous.type == "ai":
                previous_ai = previous
                break

        if previous_ai is None:
            continue

        previous_review = _REVIEW_MARKER_RE.search(previous_ai.text)
        if previous_review is None:
            continue

        # Prefix = everything the original attempt said before Review.
        previous_prefix = previous_ai.text[: previous_review.start()].rstrip()

        # Avoid carrying a closing reasoning tag if one somehow occurs before
        # the Review marker in malformed historical traces.
        previous_prefix = re.sub(
            r"\s*</reasoning>\s*$",
            "",
            previous_prefix,
            flags=re.IGNORECASE,
        )

        # Suffix = retry's Review section onward. Keep it verbatim because this
        # is where the actual correction usually appears, e.g. <submit>.
        current_suffix = current.text[current_review.start() :].lstrip()

        # The prefix normally already contains the opening <reasoning> tag.
        if re.match(r"^\s*<reasoning\b[^>]*>", previous_prefix, re.IGNORECASE):
            repaired = f"{previous_prefix}\n\n{current_suffix}"
        else:
            repaired = f"<reasoning>\n{previous_prefix}\n\n{current_suffix}"

        messages[i] = current.model_copy(update={"content": repaired})

    return messages


def _deduplicate_exact_tool_pairs(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Drop literal assistant/tool retries while preserving the first pair.

    The synthesis middleware can persist an identical retry pair more than once.
    We only remove the later pair when all of the following are identical within
    the same trace: assistant tool-call signatures, cleaned assistant text, and
    tool result text. This deliberately does not collapse merely similar
    reasoning or repeated queries whose result differs.
    """
    out = list(messages)
    i = 0
    removed = 0
    seen: set[tuple[tuple[tuple[str, str], ...], str, str]] = set()
    while i + 1 < len(out):
        assistant, tool = out[i : i + 2]
        signature = _tool_call_signature(assistant)
        if signature is not None and tool.type == "tool":
            key = (
                signature,
                cleanup_message(assistant.text, wrap_in_reasoning_tags=False),
                tool.text,
            )
            if key in seen:
                del out[i : i + 2]
                removed += 1
                continue
            seen.add(key)
        i += 1

    if removed:
        logger.info("Removed %d exact duplicate assistant/tool retry pair(s)", removed)
    return out


def cleanup_trace(
    messages: Sequence[AnyMessage],
    terminal_tools: Collection[str] = TERMINAL_TOOLS,
    *,
    preserve_initial_warning_prefill: bool = True,
) -> list[AnyMessage]:
    # Do this before stripping terminal tools or retry warnings so the raw
    # assistant/tool pair remains recognizable.
    messages = _deduplicate_exact_tool_pairs(messages)
    out: list[AnyMessage] = []

    for m in messages:
        if m.type == "human":
            out.append(m)
        elif m.type == "ai":
            # A prefill-format retry can leave behind the rejected response
            # after its temporary warning has already been removed from the
            # LangGraph state. The middleware strips that response's calls,
            # but its provider metadata still records that it originally
            # finished by calling a tool. It is therefore not a valid,
            # standalone assistant turn.
            finish_reason = m.response_metadata.get("finish_reason")
            if finish_reason in {"tool_calls", "error"} and not m.tool_calls:
                logger.debug("Dropping rejected AI tool-call attempt during trace cleanup")
                continue

            # Provider/parser failures are represented as an AI message with
            # ``invalid_tool_calls`` but no dispatchable tool call.  The
            # synthesis driver may then request a recovery message, so
            # retaining the malformed message would create consecutive
            # assistant turns and teach the SFT model invalid tool syntax.
            # Keep raw traces untouched; this only affects the assembled
            # training/evaluation trace.
            invalid_tool_calls = getattr(m, "invalid_tool_calls", None) or []
            if invalid_tool_calls and not m.tool_calls:
                logger.debug("Dropping AI message containing only invalid tool calls during trace cleanup")
                continue

            cleaned_content = cleanup_message(m.text)
            out.append(
                m.model_copy(
                    update={
                        "content": cleaned_content,
                        # If a message contains both valid and invalid calls,
                        # preserve the valid calls but never serialize the
                        # parser artefacts into the assembled message.
                        "invalid_tool_calls": [],
                        "tool_calls": [
                            tool_call for tool_call in m.tool_calls if tool_call["name"] not in terminal_tools
                        ],
                    }
                )
            )
        elif m.type == "tool":
            out.append(m)

    # out = [m for m in out if not (isinstance(m, ToolMessage) and m.name in terminal_tools)]
    out_reversed: list[AnyMessage] = []
    skipped_terminal = False
    for m in reversed(out):
        if isinstance(m, ToolMessage) and m.name in terminal_tools and not skipped_terminal:
            skipped_terminal = True
            continue

        out_reversed.append(m)

    out = list(reversed(out_reversed))

    active_prefill: str | None = None
    preserve_next_ai_prefill = False
    has_retained_ai = False
    for i, m in enumerate(out):
        next_is_warning = i + 1 < len(out) and TEMP_WARNING_CHECK(out[i + 1])
        if TEMP_WARNING_CHECK(m) and m.name == TEMP_WARNING_MAKE("prefill"):
            active_prefill = _warning_prefill_content(m)
            # Preserve a prefill only when it becomes the first assistant turn
            # in the assembled trajectory. Every later stage prompt is removed.
            preserve_next_ai_prefill = preserve_initial_warning_prefill and not has_retained_ai
        elif m.type == "ai":
            if active_prefill is not None:
                if preserve_next_ai_prefill:
                    preserve_next_ai_prefill = False
                else:
                    out[i] = _strip_repeated_prefill(m, active_prefill)
            if not next_is_warning:
                has_retained_ai = True

    for i, m in reversed(list(enumerate(out[:]))):
        if ((m.type == "tool" and m.status == "error") or TEMP_WARNING_CHECK(m)) and i > 0:
            out.pop(i)
            # Warnings/errors normally follow the assistant message that
            # caused them.  If that message was already removed (for
            # example, because it contained only an invalid tool call), do
            # not accidentally remove the user's prompt as well.
            if out[i - 1].type == "ai":
                out.pop(i - 1)

    return out


def _protocol_header(plan: QueryPlan, step_idx: int) -> str:
    total_steps = len(plan.steps)
    objective = f"Objective {step_idx + 1}/{total_steps}: {plan.steps[step_idx].fixed_step_initial_thought}"
    if step_idx == 0 and total_steps > 1:
        return f"Goal: {plan.question}\n\nPlan:\n{plan.fixed_prose}\n\n{objective}"
    if step_idx == 0:
        return f"Goal: {plan.fixed_prose}\n\n{objective}"
    return objective


def _strip_repeated_stage_headers(
    messages: list[AnyMessage],
    plan: QueryPlan,
    step_idx: int,
    *,
    keep_first: bool,
) -> list[AnyMessage]:
    """Keep one stage header while preserving retry reasoning and tool calls."""
    marker = f"Objective {step_idx + 1}/{len(plan.steps)}:"
    seen = not keep_first
    for index, message in enumerate(messages):
        if message.type != "ai" or marker not in message.text:
            continue
        if not seen:
            seen = True
            continue
        content = re.sub(
            rf"(<reasoning\b[^>]*>\s*){re.escape(marker)}\s*",
            r"\1",
            message.text,
            count=1,
            flags=re.IGNORECASE,
        )
        messages[index] = message.model_copy(update={"content": content})
    return messages


def _normalize_stage_protocol(
    messages: list[AnyMessage],
    plan: QueryPlan,
    step_idx: int,
) -> list[AnyMessage]:
    """Canonicalize stage headers without duplicating stale/raw protocol text."""

    total_steps = len(plan.steps)
    marker = f"Objective {step_idx + 1}/{total_steps}:"

    def _replace_leading_stage_header(content: str) -> str:
        """
        Remove an existing leading Goal/Plan/Objective protocol block from the
        reasoning body, regardless of its exact prose, then prepend the current
        canonical header derived from ``plan``.

        This is intentionally structural rather than exact-text based so that
        patched plans, historical prompt versions, or paraphrased prefills do
        not result in duplicated headers.
        """
        reasoning_match = re.match(
            r"^(?P<open>\s*<reasoning\b[^>]*>)(?P<body>.*)$",
            content,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if reasoning_match is None:
            return content

        open_tag = reasoning_match.group("open")
        body = reasoning_match.group("body").lstrip("\n")

        if step_idx == 0:
            # Match a leading:
            #
            # Goal: ...
            #
            # Plan:
            # ...
            #
            # Objective 1/n: ...
            #
            # The Goal/Plan prose is deliberately matched non-greedily and is
            # not compared against the current plan text.
            protocol_match = re.match(
                rf"""
                ^\s*
                Goal:\s*.*?
                \n\s*
                (?:
                    Plan:\s*.*?
                    \n\s*
                )?
                Objective\s+1/{total_steps}:\s*[^\n]*
                (?:\n\s*)?
                """,
                body,
                flags=re.IGNORECASE | re.DOTALL | re.VERBOSE,
            )

            if protocol_match is not None:
                body = body[protocol_match.end() :].lstrip("\n")

        else:
            # Later stages may contain either the canonical Objective i/n:
            # heading or the historical "New Objective:" transition.
            body = re.sub(
                rf"""
                ^\s*
                (?:
                    {re.escape(marker)}
                    |
                    New\ Objective:
                )
                \s*[^\n]*
                (?:\n\s*)?
                """,
                "",
                body,
                count=1,
                flags=re.IGNORECASE | re.VERBOSE,
            ).lstrip("\n")

        header = _protocol_header(plan, step_idx)
        return f"{open_tag}\n{header}\n\n{body}"

    # First canonicalize historical "New Objective:" labels anywhere in later
    # stage messages. Some retries contain a completed previous-stage response
    # followed by the transition in the same assistant turn, so these cannot
    # always be treated as leading headers.
    if step_idx > 0:
        legacy_replaced_indices: set[int] = set()

        for index, message in enumerate(messages):
            if message.type != "ai":
                continue

            content = re.sub(
                r"(^|\n)New Objective:\s*",
                lambda match: f"{match.group(1)}{marker} ",
                message.text,
                flags=re.IGNORECASE,
            )

            if content != message.text:
                messages[index] = message.model_copy(update={"content": content})
                legacy_replaced_indices.add(index)
    else:
        legacy_replaced_indices = set()

    # Find the first substantive assistant reasoning message for this stage and
    # ensure it carries exactly one canonical stage header.
    for index, message in enumerate(messages):
        if message.type != "ai" or not has_nonempty_reasoning(message):
            continue

        content = message.text

        if index in legacy_replaced_indices:
            # A historical transition occurred somewhere inside this message.
            # If it is not the leading stage header, preserve the causal order
            # and only canonicalize the label in place.
            reasoning_match = re.match(
                r"^\s*<reasoning\b[^>]*>\s*",
                content,
                flags=re.IGNORECASE,
            )
            if reasoning_match is None:
                continue

            body = content[reasoning_match.end() :]
            leading_marker = re.match(
                rf"^\s*{re.escape(marker)}",
                body,
                flags=re.IGNORECASE,
            )

            if leading_marker is None:
                # The Objective transition occurs later in the same reasoning
                # block after previous-stage material. Do not prepend a new
                # header before that material.
                messages[index] = message.model_copy(update={"content": content})
                return _strip_repeated_stage_headers(
                    messages,
                    plan,
                    step_idx,
                    keep_first=True,
                )

        messages[index] = message.model_copy(update={"content": _replace_leading_stage_header(content)})
        break

    return _strip_repeated_stage_headers(
        messages,
        plan,
        step_idx,
        keep_first=True,
    )


def _merge_adjacent_assistant_reasoning(
    previous: AIMessage, current: AIMessage, *, deduplicate: bool = True
) -> AIMessage:
    """Join stage conclusions without serializing consecutive assistant turns."""
    previous_content = previous.text.rstrip()
    current_content = current.text.lstrip()
    previous_content = re.sub(r"\s*</reasoning>\s*$", "", previous_content, flags=re.IGNORECASE)
    current_content = re.sub(r"^<reasoning\b[^>]*>\s*", "", current_content, flags=re.IGNORECASE)
    # Retry/context messages often contain the complete previous response plus
    # an appended transition. Prefer that longer prefix-compatible message;
    # blindly concatenating would duplicate the entire SQL summary.
    if not deduplicate:
        content = f"{previous_content}\n\n{current_content}"
    else:
        previous_key = re.sub(r"^<reasoning\b[^>]*>\s*", "", previous_content, flags=re.IGNORECASE).strip()
        current_key = current_content.strip()
        if current_key.startswith(previous_key):
            content = (
                f"<reasoning>\n{current_content}"
                if previous.text.lstrip().lower().startswith("<reasoning")
                else current_content
            )
        elif previous_key.startswith(current_key):
            content = previous_content
        else:
            content = f"{previous_content}\n\n{current_content}"
    return current.model_copy(update={"content": content})


def _remove_consecutive_duplicate_prefill(messages: list[AnyMessage], query_plan: QueryPlan) -> list[AnyMessage]:
    def get_looking_for(s: int):
        return ("Goal:", "Plan:", f"Objective {s}/{len(query_plan.steps)}:")

    current_step = 1
    seen = False

    for i in range(len(messages) - 1):
        if messages[i].type != "ai":
            continue

        looking_for = get_looking_for(current_step)
        if all(check_str in messages[i].text for check_str in looking_for):
            if not seen:
                seen = True
            else:
                continue_from_idx = messages[i].text.find("\n", messages[i].text.find(looking_for[-1]), -1)
                messages[i] = messages[i].model_copy(
                    update={"content": "<reasoning>\n" + messages[i].text[continue_from_idx:].lstrip()}
                )
        else:
            next_looking_for = get_looking_for(current_step + 1)
            if all(check_str in messages[i].text for check_str in next_looking_for):
                current_step += 1
                seen = True

    return messages


def _remove_repeated_leading_current_objective_text(
    messages: list[AnyMessage], query_plan: QueryPlan
) -> list[AnyMessage]:
    """
    sometimes, agent repeats current objective text in every message. e.g.,

    M0:
    <reasoning>
    ...
    Objective 2/2: Next, I need to check each recipient's birth country and calculate the percentage ...

    I need to find the birth_country column in the Person table and verify what values are stored for USA. Let me ...
    </reasoning>
    M1:
    <reasoning>
    Next, I need to check each recipient's birth country and calculate the percentage of those born in the USA.
    ...
    </reasoning>
    M3...
    """

    try:
        current_step, current_objective = next(
            (i + 1, cast(str, query_plan.steps[i].fixed_step_initial_thought))
            for i in range(len(query_plan.steps))
            if query_plan.steps[i].fixed_step_initial_thought
        )
    except StopIteration:
        return messages

    seen = False

    def get_next_objective(step: int) -> str | None:
        next_step = step + 1
        if next_step <= len(query_plan.steps):
            return query_plan.steps[next_step - 1].fixed_step_initial_thought
        return None

    for i in range(len(messages)):
        if messages[i].type != "ai":
            continue

        if current_objective and current_objective in messages[i].text:
            if not seen:
                seen = True
            else:
                continue_from_idx = messages[i].text.find("\n", messages[i].text.find(current_objective), -1)
                messages[i] = messages[i].model_copy(
                    update={"content": "<reasoning>\n" + messages[i].text[continue_from_idx:].lstrip()}
                )
        else:
            next_objective = get_next_objective(current_step)
            if next_objective and next_objective in messages[i].text:
                current_step += 1
                current_objective = next_objective
                seen = True

    return messages


class LiveCleanupMiddleware[StateT: AgentState](AgentMiddleware[StateT, MiddlewareContext]):
    @override
    async def abefore_model(self, state: StateT, runtime: Runtime[MiddlewareContext]) -> dict[str, Any]:
        def _strip_warnings() -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
            remove_ids = set[str]()
            messages_copy = state["messages"][:]
            prefill_messages = ((i, message) for i, message in enumerate(messages_copy) if TEMP_WARNING_CHECK(message))

            for idx, prefill_msg in prefill_messages:
                bad_message_id = messages_copy[idx - 1].id
                prefill_msg_id = prefill_msg.id

                # only clean up after the agent follows the prefill instructions
                if len(messages_copy) <= idx + 1:
                    continue

                assert bad_message_id is not None and prefill_msg_id is not None
                remove_ids.update({bad_message_id, prefill_msg_id})

            return {"messages": [RemoveMessage(id=msg_id) for msg_id in remove_ids]}

        def _fix_bad_format() -> dict[str, Any]:
            last_ai_message = state["messages"][-1]
            if last_ai_message.type != "ai":
                return {}

            if last_ai_message.response_metadata.get("finish_reason") != "stop":
                return {}

            no_called_tool = last_ai_message.response_metadata.get("finish_reason") != "tool_calls"
            if no_called_tool:
                return {
                    "messages": [
                        last_ai_message,
                        HumanMessage(
                            content=(
                                "**System Error:** You did not call any tools in your last message. Please ensure you "
                                "are calling the appropriate tools with the proper tags as needed."
                            ),
                            name=TEMP_WARNING_MAKE("bad_format"),
                        ),
                    ]
                }

            updated_ai_message = last_ai_message.model_copy(update={"tool_calls": []})

            warning_message = (
                "**System Error:** Your last message was not properly formatted. Please ensure your both "
                "internal thinking tags are properly closed, as well as reasoning "
                "tags. Furthermore, tool calls "
                "must not be contained inside reasoning tags. Please fix the formatting."
            )
            # if no_called_tool:
            #     warning_message += (
            #         "\n"
            #         "**System Error:** You did not call any tools in your last message. Please ensure you are "
            #         "calling the appropriate tools as needed."
            #     )

            return {
                "messages": [
                    updated_ai_message,
                    HumanMessage(content=warning_message, name=TEMP_WARNING_MAKE("bad_format")),
                ]
            }

        return _fix_bad_format()  # or _strip_warnings()

    @override
    async def aafter_model(self, state: StateT, runtime: Runtime[MiddlewareContext]) -> dict[str, Any]:
        def _fix_prefill() -> dict[str, Any]:
            prefill_content = runtime.context.prefill_content or runtime.context.prefill_check
            prefill_check = runtime.context.prefill_check or runtime.context.prefill_content

            if not prefill_content or not prefill_check:
                return {}

            ai_message = state["messages"][-1]

            if ai_message.type != "ai":
                logger.warning("Expected last message to be AIMessage, but got %s", ai_message.type)
                return {}

            if not _response_requires_prefill(state["messages"]):
                return {}

            if not _matches_prefill_check(ai_message.text, prefill_check):
                warning_message = HumanMessage(
                    content=(
                        "**System Error:** You did not follow the required prefix in your last message. "
                        "Your next assistant message must start with the exact required prefix below.\n\n"
                        "- `BEGIN REQUIRED PREFIX` and `END REQUIRED PREFIX` are delimiters only; "
                        "do not reproduce them.\n"
                        "- Do not wrap the required prefix in an additional Markdown code fence.\n"
                        "- Immediately after the required prefix, make the appropriate structured tool call "
                        "in the same assistant response. Do not add a second `<reasoning>` block "
                        "before that tool call.\n\n"
                        f"BEGIN REQUIRED PREFIX\n{prefill_content}\nEND REQUIRED PREFIX"
                    ),
                    name=TEMP_WARNING_MAKE("prefill"),
                )
                ai_message = ai_message.model_copy(update={"tool_calls": []})  # strip tool_calls
                # breakpoint()
                return {"messages": [ai_message, warning_message]}

            return {}

        def _fix_tool_call_without_reasoning() -> dict[str, Any]:
            ai_message = state["messages"][-1]
            if ai_message.type != "ai" or not ai_message.tool_calls or has_nonempty_reasoning(ai_message):
                return {}

            return {
                "messages": [
                    ai_message.model_copy(update={"tool_calls": []}),
                    HumanMessage(
                        content=(
                            "**System Error:** Your last message called a tool without any reasoning. "
                            "Retry the response with a non-empty `<reasoning>...</reasoning>` block that "
                            "explains why the tool call is needed, followed by the structured tool call."
                        ),
                        name=TEMP_WARNING_MAKE("bad_format"),
                    ),
                ]
            }

        return _fix_prefill() or _fix_tool_call_without_reasoning()


SQL_RE = re.compile(r"```sql\s+(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class SqlFixMiddleware[StateT: CustomState](AgentMiddleware[StateT, MiddlewareContext]):
    def __init__(
        self,
        db_env: DbEnvironment,
        qualify_columns: bool = True,
        rules: Sequence[OptimizerFn] = optimize_sql.FALLBACK_STYLE_OPTIMIZER_RULES,
    ):
        super().__init__()
        self.db_env = db_env
        self.qualify_columns = qualify_columns
        self.rules = rules

    def _optimize_sql(self, sql: str, state: Mapping[str, Any]) -> str:
        db_meta = self.db_env.get_db_info(state["example"].db_id)

        try:
            optimized_sql = optimize_sql.optimize_query(
                sql,
                dialect=optimize_sql.DIALECT,
                db_metadata=db_meta,
                mapping_schema=db_meta.get_mapping_schema(optimize_sql.DIALECT),
                schema_case_mapping=db_meta.get_schema_case_mapping(),
                validate=False,
                rules=self.rules,
                qualify_columns=self.qualify_columns,
            ).sql(dialect=optimize_sql.DIALECT, pretty=True)
        except SqlglotError as e:
            logger.warning(f"Failed to optimize SQL: {e}")
            return sql

        return optimized_sql

    # @override
    # async def awrap_tool_call(
    #     self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
    # ) -> ToolMessage | Command[Any]:

    #     def _patch_call():
    #         if request.tool_call["name"] in {"run_sql", "submit_sql"}:
    #             sql = request.tool_call["args"].get("sql")
    #             if not sql:
    #                 return request

    #             tool_call = copy(request.tool_call)
    #             tool_call["args"]["sql"] = self._optimize_sql(sql, request.state)

    #             return request.override(tool_call=tool_call)

    #         return request

    #     request = _patch_call()
    #     return await handler(request)

    @override
    async def aafter_model(self, state: StateT, runtime: Runtime[MiddlewareContext]) -> dict[str, Any] | None:
        def _format_message_sql() -> dict[str, Any]:
            last_message = state["messages"][-1]
            if last_message.type != "ai":
                return {}

            message_content = last_message.text
            if not message_content:
                return {}

            def sub_fn(match: re.Match[str]) -> str:
                sql = match.group(1)
                optimized_sql = self._optimize_sql(sql, state)
                return f"```sql\n{optimized_sql}\n```"

            message_content = SQL_RE.sub(sub_fn, message_content)

            updated_tool_calls = last_message.tool_calls.copy()
            seen_sql = False
            for tool_call in last_message.tool_calls:
                if tool_call["name"] in {"run_sql", "submit_sql"}:
                    sql = tool_call["args"].get("sql")
                    if sql:
                        seen_sql = True
                        optimized_sql = self._optimize_sql(sql, state)
                        tool_call["args"]["sql"] = optimized_sql

            if not seen_sql:
                return {}

            updated_message = last_message.model_copy(
                update={"content": message_content, "tool_calls": updated_tool_calls}
            )
            return {"messages": [updated_message]}

        return _format_message_sql()


class ConsecutiveModelErrorLimitExceeded(Exception):
    """Raised when the model makes too many consecutive errors most recently."""

    pass


class ConsecutiveErrorLimitMiddleware[StateT: CustomState](AgentMiddleware[StateT, MiddlewareContext]):
    def __init__(self, limit: int) -> None:
        super().__init__()
        if limit < 1:
            raise ValueError("Limit must be at least 1")
        self.limit = limit

    @override
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        current_streak = 0

        # Iterate through messages to find the streak leading up to the current state
        for i in range(len(messages) - 1):
            msg = messages[i]

            if isinstance(msg, AIMessage):
                next_msg = messages[i + 1]
                is_error = False

                # Check if the following message matches the error conditions
                if (
                    isinstance(next_msg, ToolMessage)
                    and getattr(next_msg, "status", None) == "error"
                    or (
                        isinstance(next_msg, HumanMessage)
                        and isinstance(next_msg.content, str)
                        and "System Error" in next_msg.content
                    )
                ):
                    is_error = True

                if is_error:
                    current_streak += 1
                else:
                    # Reset streak if an AI message is followed by a successful execution/response
                    current_streak = 0

        # Only evaluate the streak AFTER looping through all past messages
        if current_streak >= self.limit:
            raise ConsecutiveModelErrorLimitExceeded(
                f"Agent halted: The model is currently stuck in a loop of {self.limit} consecutive errors."
            )

        return {}

    @override
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Async check for consecutive errors."""
        return self.before_model(state, runtime)

    @override
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """No operation required after the model call."""
        return None

    @override
    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Async no operation required after the model call."""
        return None


@wrap_tool_call
async def handle_tool_errors(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
) -> ToolMessage | Command[Any]:
    try:
        return await handler(request)
    except LLMInputError as e:
        return ToolMessage(content=str(e), tool_call_id=request.tool_call["id"])


env = SandboxedEnvironment()

_MACROS_STR = """\
{%- macro render_sql_with_results(query_data) -%}
```sql
{{ query_data["sql"] | trim }}
```
{%- if query_data.get("results") %}
{% for row in query_data["results"] -%}
{{ row }}
{% endfor -%}
{%- endif -%}
({{ (query_data.get("results") or []) | length }} out of {{ query_data.get("total", "unknown") }} total rows)
{%- endmacro %}

{%- macro render_results_summary(summary) -%}
{%- if summary -%}
{%- if summary.saved_columns_with_info -%}
{% for _, col_detail in summary.saved_columns_with_info -%}
{{ col_detail }}
{% endfor -%}
{%- endif -%}
{%- if summary.other_seen_columns_with_info %}

{% for _, col_detail in summary.other_seen_columns_with_info -%}
{{ col_detail }}
{% endfor -%}
{%- endif -%}
{%- if summary.queries_executed %}

Queries you ran:
- do **not** need to be rerun
- saved so easily referenced and used as CTEs or subqueries in future steps
{% for query_data in summary.queries_executed -%}
{{ render_sql_with_results(query_data) }}
{% endfor -%}
{%- endif -%}
{%- if summary.per_step_submitted_sqls %}

Objectives you completed:
{% for sql_data in summary.per_step_submitted_sqls -%}
* {{ summary.query_plan.steps[loop.index0].fixed_step_initial_thought }}
```sql
{{ sql_data["sql"] | trim }}
```
{% endfor -%}
{%- endif -%}
{%- endif -%}
{%- endmacro -%}
"""
_MACROS_TEMPLATE = env.from_string(_MACROS_STR)
RESULTS_SUMMARY_FN = _MACROS_TEMPLATE.module.render_results_summary  # pyright: ignore[reportAttributeAccessIssue]
RENDER_SQL_WITH_RESULTS_FN = _MACROS_TEMPLATE.module.render_sql_with_results  # pyright: ignore[reportAttributeAccessIssue]


def summarize_results(results: StepResults, up_to: int | None = -1) -> ResultsSummary:
    summary = ResultsSummary(question_id=results.question_id, query_plan=results.query_plan)

    results_slice = results.step_results[: up_to + 1] if up_to is not None and up_to >= 0 else results.step_results

    for step_result in results_slice:
        summary.seen_columns.update(step_result.linking_trace.seen_columns)
        summary.saved_columns.extend(step_result.linking_trace.saved_columns)
        summary.queries_executed.extend(step_result.linking_trace.queries_executed)

        if step_result.sql_trace:
            summary.queries_executed.extend(step_result.sql_trace.queries_executed)
            summary.per_step_submitted_sqls.append(
                {
                    "sql": step_result.sql_trace.final_sql,
                    "alias": step_result.sql_trace.final_sql_alias,
                }
            )

    summary.last_linking_reasoning = next(
        (
            extract_final_reasoning(cleanup_trace(step_result.linking_trace.messages))
            for step_result in reversed(results.step_results)
            if step_result.linking_trace
            if step_result.linking_trace.messages
        ),
        None,
    )

    summary.last_sql_reasoning = next(
        (
            extract_final_reasoning(cleanup_trace(step_result.sql_trace.messages))
            for step_result in reversed(results.step_results)
            if step_result.sql_trace
            if step_result.sql_trace.messages
        ),
        None,
    )

    return summary


def extract_final_reasoning(messages: Sequence[AnyMessage]) -> str:
    for m in reversed(messages):
        if m.type != "ai" or not m.text:
            continue

        matches = RE_REASONING.findall(m.text)
        if matches:
            return matches[-1].strip()

        return m.text.strip()

    return ""


DEFAULT_SYNTHESIS_PATH = Path("./synthesis")


def setup_environment(
    synthesis_dir: Path = DEFAULT_SYNTHESIS_PATH,
    plans_file: Path | None = None,
) -> Environment:
    db_env = DbEnvironment(db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN))
    search_env = SemanticSearchEnvironment()

    plans_path = plans_file or synthesis_dir / "plans_merged_train-polished-train.jsonl"
    query_plans = [QueryPlan.model_validate_json(line) for line in plans_path.read_text().splitlines()]
    plans_by_id = {p.question_id: p for p in query_plans}

    exs = [
        ex
        for line in paths.DEFAULT_MERGED_POLISHED_TRAIN_PATH.read_text().splitlines()
        if "revisql" in (ex := models.ExampleEntry.model_validate_json(line)).original_question_id
        if ex.current_sql.sql is not None
        if ex.question_id in plans_by_id
    ]

    return Environment(
        db_env=db_env,
        search_env=search_env,
        exs_by_id={ex.question_id: ex for ex in exs},
        query_plans_by_id=plans_by_id,
        synthesis_dir=synthesis_dir,
    )


def trace_path(question_id: str, synthesis_dir: Path) -> Path:
    return synthesis_dir / f"trace_{question_id.replace('/', '_')}.json"


def load_results(question_id: str, synthesis_dir: Path) -> StepResults | None:
    p = trace_path(question_id, synthesis_dir)
    return StepResults.model_validate_json(p.read_text()) if p.exists() else None


def persist_results(results: StepResults, synthesis_dir: Path, file_name_suffix: str = "") -> Path:
    p = trace_path(results.question_id, synthesis_dir)
    p = p.with_name(p.stem + file_name_suffix + p.suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(results.model_dump_json())
    with p.with_suffix(".yaml").open("w") as f:
        yaml.safe_dump(results.model_dump(), f, sort_keys=False)
    logger.info("Persisted results to %s", p)
    return p


def assemble_final_trace(results: StepResults) -> list[AnyMessage]:
    """Stitch stages into one continuous agent trajectory without stage prompts."""
    out = list[AnyMessage]()
    final_sql: str | None = None

    results = results.model_copy(update={"query_plan": patch_plans(results.query_plan)})

    for step_result in results.step_results:
        assert step_result.sql_trace is not None
        is_initial_trace = not out
        linking_messages = cleanup_trace(
            step_result.linking_trace.messages,
            preserve_initial_warning_prefill=is_initial_trace,
        )
        sql_trace_messages = _repair_lazy_retry_reasoning_from_review(step_result.sql_trace.messages)
        sql_messages = cleanup_trace(
            sql_trace_messages,
            preserve_initial_warning_prefill=False,
        )
        assert linking_messages and linking_messages[0].type == "human"
        assert sql_messages and sql_messages[0].type == "human"

        retained_linking_messages = linking_messages[:-1] if is_initial_trace else linking_messages[1:-1]
        if any(message.type == "ai" and has_nonempty_reasoning(message) for message in retained_linking_messages):
            linking_messages = _normalize_stage_protocol(linking_messages, results.query_plan, step_result.step_idx)
            sql_messages = _strip_repeated_stage_headers(
                sql_messages, results.query_plan, step_result.step_idx, keep_first=False
            )
        else:
            sql_messages = _normalize_stage_protocol(sql_messages, results.query_plan, step_result.step_idx)
            if results.enable_run_sql and any(
                message.type == "ai" and re.search(r"(?:^|\n)New Objective:\s*", message.text, re.IGNORECASE)
                for message in linking_messages
            ):
                # Carried-forward linking context can contain the historical
                # transition label even when its SQL-stage counterpart was
                # normalized. Canonicalize that label in place before merging
                # the context with the next tool-calling message.
                linking_messages = _normalize_stage_protocol(linking_messages, results.query_plan, step_result.step_idx)
            else:
                linking_messages = _strip_repeated_stage_headers(
                    linking_messages, results.query_plan, step_result.step_idx, keep_first=False
                )
            if any(
                message.type == "ai"
                and f"Objective {step_result.step_idx + 1}/{len(results.query_plan.steps)}:" in message.text
                for message in linking_messages[1:]
            ):
                # The linking context already carries this stage transition;
                # keep the SQL continuation's reasoning but remove its second
                # copy of the header.
                sql_messages = _strip_repeated_stage_headers(
                    sql_messages, results.query_plan, step_result.step_idx, keep_first=False
                )

        if out and not results.enable_run_sql:
            # Without run_sql, each decomposition stage commonly ends in an
            # assistant-only conclusion. Dropping that conclusion makes all
            # intermediate objectives disappear; retaining it verbatim would
            # create consecutive assistant turns. Merge it with the next
            # stage's first assistant response instead.
            incoming_messages = linking_messages[1:-1] + sql_messages[1:]
            if (
                incoming_messages
                and out[-1].type == "ai"
                and incoming_messages[0].type == "ai"
                and not out[-1].tool_calls
            ):
                out[-1] = _merge_adjacent_assistant_reasoning(out[-1], incoming_messages[0], deduplicate=False)
                incoming_messages = incoming_messages[1:]
            out.extend(incoming_messages)
        elif out:
            # Keep the prior stage's final SQL summary.  Later linking traces
            # commonly begin by replaying that same summary as context; the
            # old implementation popped it and then sliced it away, silently
            # swallowing the completed-stage reasoning before the transition.
            linking_body = linking_messages[1:-1]
            if linking_body and out[-1].type == "ai" and not out[-1].tool_calls and linking_body[0].type == "ai":
                if out[-1].text.strip() == linking_body[0].text.strip():
                    linking_body = linking_body[1:]
                else:
                    out[-1] = _merge_adjacent_assistant_reasoning(out[-1], linking_body[0])
                    linking_body = linking_body[1:]
            out.extend(linking_body)
        else:
            # Keep only the initial question-bearing prompt, never the prompts
            # injected internally at later decomposition stages.
            out.extend(linking_messages[:-1])

        if is_initial_trace or results.enable_run_sql:
            sql_body = sql_messages[1:]
            # A later SQL stage starts with the next objective's assistant
            # message.  If the prior stage ended with its final summary, fold
            # that summary into this tool-calling message instead of emitting
            # two consecutive assistant turns (or dropping the summary).
            if out and sql_body and out[-1].type == "ai" and not out[-1].tool_calls and sql_body[0].type == "ai":
                out[-1] = _merge_adjacent_assistant_reasoning(out[-1], sql_body[0])
                sql_body = sql_body[1:]
            out.extend(sql_body)
        final_sql = step_result.sql_trace.final_sql

    assert final_sql is not None
    answer_block = f"<answer>\n```sql\n{final_sql}\n```\n</answer>"
    out[-1].content += f"\n\n{answer_block}"

    out = _remove_consecutive_duplicate_prefill(out, results.query_plan)
    out = _remove_repeated_leading_current_objective_text(out, results.query_plan)

    return out
