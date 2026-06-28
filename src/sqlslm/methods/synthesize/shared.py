from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Awaitable, Callable, Collection, Sequence
from copy import copy
from typing import Any, NotRequired, cast, override

import dotenv
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents.middleware.types import AgentMiddleware, ToolCallRequest
from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.messages import BaseMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.optimizer import OptimizerFn
from typing_extensions import TypedDict

from sqlslm import models, optimize_sql
from sqlslm.methods.envs import DbEnvironment
from sqlslm.methods.state import CustomStateLangchain as CustomState

from .decomposition import QueryComposition, QueryPlan

dotenv.load_dotenv()

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic.*")

logger = logging.getLogger(__name__)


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
    | \s*\b(?:let\s+me|i\s+will)[^\.\n]*(?:note|proceed|overrule|submit)[^\.\n]*\.?
    | \s*\bi\s+am\s+confident\s+this\s+is\s+the\s+complete\s+set\s+of\s+columns[^\.\n]*\.?
    """,
    re.VERBOSE | re.IGNORECASE,
)


class BaseSynthesisState(CustomState):
    db_info: models.DbInfo
    finished: bool
    query_plan: QueryPlan
    current_step: int


def cleanup_message(text: str, wrap_in_reasoning_tags: bool = True) -> str:
    if not text:
        return ""

    cleaned_text = CLEANUP_RE.sub("", text)

    match = re.search(r"<reasoning\b[^>]*>(.*?)(?:</reasoning>|$)", cleaned_text, flags=re.DOTALL | re.IGNORECASE)

    if match:
        cleaned_text = match.group(1).strip()
    else:
        cleaned_text = re.sub(r"</reasoning\b[^>]*>", "", cleaned_text, flags=re.IGNORECASE)

    cleaned_text = cleaned_text.strip()
    if wrap_in_reasoning_tags:
        cleaned_text = f"<reasoning>\n{cleaned_text}\n</reasoning>"

    return cleaned_text


TERMINAL_TOOLS = frozenset({"note_columns", "submit_sql"})


def cleanup_trace(
    messages: Sequence[BaseMessage], terminal_tools: Collection[str] = TERMINAL_TOOLS
) -> list[AnyMessage]:
    out: list[AnyMessage] = []

    for m in messages:
        if m.type == "human":
            out.append(cast(HumanMessage, m))
        elif m.type == "ai":
            cleaned_content = cleanup_message(m.text)
            out.append(
                cast(
                    AIMessage,
                    m.model_copy(
                        update={
                            "content": cleaned_content,
                            "tool_calls": [
                                tool_call
                                for tool_call in cast(AIMessage, m).tool_calls
                                if tool_call["name"] not in terminal_tools
                            ],
                        }
                    ),
                )
            )
        elif m.type == "tool":
            out.append(cast(ToolMessage, m))

    # out = [m for m in out if not (isinstance(m, ToolMessage) and m.name in terminal_tools)]
    out_reversed: list[AnyMessage] = []
    skipped_terminal = False
    for m in reversed(out):
        if isinstance(m, ToolMessage) and m.name in terminal_tools and not skipped_terminal:
            skipped_terminal = True
            continue

        out_reversed.append(m)

    out = list(reversed(out_reversed))

    for i, m in reversed(list(enumerate(out[:]))):
        # if not isinstance(m, ToolMessage):
        #     continue
        # if not TEMP_WARNING_CHECK(m):
        #     continue

        #  and m.text.strip().startswith("Error:")
        if m.type == "tool" and m.status == "error" or TEMP_WARNING_CHECK(m):
            out.pop(i)
            out.pop(i - 1)

    return out


class MiddlewareContext(BaseModel):
    prefill_check: str | None = None
    prefill_content: str | None = None


class LiveCleanupMiddleware[StateT: BaseSynthesisState](AgentMiddleware[StateT, MiddlewareContext]):
    @override
    async def abefore_model(self, state: StateT, runtime: Runtime[MiddlewareContext]) -> dict[str, Any]:
        def _strip_warnings() -> dict[str, Any]:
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

            logger.info(f"Removing {remove_ids}")
            # if remove_ids:
            #     breakpoint()
            return {"messages": [RemoveMessage(id=msg_id) for msg_id in remove_ids]}

        def _fix_bad_format() -> dict[str, Any]:
            last_ai_message = state["messages"][-1]
            if last_ai_message.type != "ai":
                return {}

            if last_ai_message.response_metadata.get("finish_reason") != "stop":
                return {}

            updated_ai_message = last_ai_message.model_copy(update={"tool_calls": []})

            return {
                "messages": [
                    updated_ai_message,
                    HumanMessage(
                        content=(
                            "**System Error:** Your last message was not properly formatted. Please ensure your both "
                            "internal thinking tags are properly closed (<think>...</think>), as well as reasoning "
                            "tags (<reasoning>...</reasoning>). Furthermore, tool calls (<tool_call>...</tool_call>) "
                            "must not be contained inside reasoning tags. Please fix the formatting."
                        ),
                        name=TEMP_WARNING_MAKE("bad_format"),
                    ),
                ]
            }

        return _fix_bad_format() or _strip_warnings()

    @override
    async def aafter_model(self, state: StateT, runtime: Runtime[MiddlewareContext]) -> dict[str, Any]:
        def _fix_prefill() -> dict[str, Any]:
            prefill_content = runtime.context.prefill_content or runtime.context.prefill_check
            prefill_check = runtime.context.prefill_check or runtime.context.prefill_content

            if not prefill_content:
                return {}

            assert prefill_check is not None

            if len(state["messages"]) != 2:
                return {}

            ai_message = state["messages"][-1]

            if ai_message.type != "ai":
                logger.warning("Expected last message to be AIMessage, but got %s", ai_message.type)
                return {}

            if not ai_message.text.strip().startswith(prefill_check.strip()):
                warning_message = HumanMessage(
                    content=(
                        f"**System Error:** You did not follow the system instructions in your last message. "
                        f"To fix this, as prescribed, repeat at the start of your next message EXACTLY:\n"
                        f"```\n{prefill_content}\n```\n"
                    ),
                    name=TEMP_WARNING_MAKE("prefill"),
                )
                ai_message = ai_message.model_copy(update={"tool_calls": []})  # strip tool_calls
                # breakpoint()
                return {"messages": [ai_message, warning_message]}

            return {}

        return _fix_prefill()


class SqlFixMiddleware[StateT: CustomState](AgentMiddleware[StateT]):
    def __init__(
        self,
        db_env: DbEnvironment,
        qualify_columns: bool = True,
        rules: Sequence[OptimizerFn] = optimize_sql.STYLE_OPTIMIZER_RULES,
    ):
        super().__init__()
        self.db_env = db_env
        self.qualify_columns = qualify_columns
        self.rules = rules

    @override
    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
    ) -> ToolMessage | Command[Any]:
        def _patch_call():
            if request.tool_call["name"] == "run_sql":
                sql = request.tool_call["args"].get("sql")
                if not sql:
                    return request

                tool_call = copy(request.tool_call)

                db_meta = self.db_env.get_db_info(request.state["example"].db_id)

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
                    return request

                tool_call["args"]["sql"] = optimized_sql

                return request.override(tool_call=tool_call)

            return request

        request = _patch_call()
        return await handler(request)


class ExecutedQuery(TypedDict, extra_items=Any):
    sql: str
    results: NotRequired[list[tuple[Any, ...]] | None]
    total: int


class LinkingTrace(BaseModel):
    question_id: str
    composition_step: str
    messages: list[AnyMessage]
    finished: bool
    seen_columns: set[tuple[str, str]]
    saved_columns: list[str]
    queries_executed: list[ExecutedQuery]

    @property
    def final_reasoning(self) -> str:
        """Extracts the final <reasoning> block just before the tool call."""
        for m in reversed(self.messages):
            if m.type == "ai" and m.text:
                text = m.text
                if "<reasoning>" in text:
                    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
                    return match.group(1).strip() if match else text
                return text
        return ""


class SqlTrace(BaseModel):
    question_id: str
    composition_step: str
    messages: list[AnyMessage]
    queries_executed: list[ExecutedQuery]
    final_sql: str
    final_sql_alias: str
    final_sql_result: list[tuple[Any, ...]]
    final_sql_result_hash: str | None = None


class StepResult(BaseModel):
    step_idx: int
    linking_trace: LinkingTrace
    sql_trace: SqlTrace | None = None


class StepResults(BaseModel):
    question_id: str
    query_plan: QueryPlan
    step_results: list[StepResult]

    @property
    def current_step_idx(self):
        if not self.step_results:
            logger.warning("using step index on empty step results")

        return len(self.step_results) - 1

    @property
    def current_step(self) -> QueryComposition:
        return self.query_plan.steps[self.current_step_idx]


class GeneratedSql(TypedDict):
    sql: str
    alias: str
    # results: list[tuple[Any, ...]]


class ResultsSummary(BaseModel):
    question_id: str
    query_plan: QueryPlan
    last_linking_reasoning: str | None = None
    last_sql_reasoning: str | None = None
    seen_columns: set[tuple[str, str]] = Field(default_factory=set)
    saved_columns: list[str] = Field(default_factory=list)
    queries_executed: list[ExecutedQuery] = Field(default_factory=list)
    per_step_submitted_sqls: list[GeneratedSql] = Field(default_factory=list)

    @property
    def column_infos(self) -> dict[str, str]:
        return dict(self.seen_columns)

    @property
    def saved_columns_with_info(self) -> list[tuple[str, str]]:
        return [(col, self.column_infos[col]) for col in self.saved_columns]

    @property
    def other_seen_columns_with_info(self) -> list[tuple[str, str]]:
        return [(col, info) for col, info in self.seen_columns if col not in self.saved_columns]


env = SandboxedEnvironment()

_MACROS = """\
{%- macro render_sql_with_results(query_data) -%}
```sql
{{ query_data["sql"] }}
```
{% for row in query_data.get("results", []) -%}
{{ row }}
{% endfor -%}
({{ query_data.get("results", []) | length }} out of {{ query_data.get("total", "unknown") }} total rows)
{%- endmacro -%}

{%- macro render_results_summary(summary) -%}
{%- if summary -%}
Tentatively Relevant Columns:
{% for _, col_detail in summary.saved_columns_with_info -%}
{{ col_detail }}
{% endfor -%}
{% if summary.other_seen_columns_with_info -%}

Other Explored Columns:
{% for _, col_detail in summary.other_seen_columns_with_info -%}
{{ col_detail }}
{% endfor -%}
{% endif -%}
{% if summary.queries_executed -%}

Queries Noted:
- do **not** need to be rerun
- saved so easily referenced and used as CTEs or subqueries in future steps
{% for query_data in summary.queries_executed %}
{{ render_sql_with_results(query_data) }}
{% endfor -%}
{% endif -%}
{% if summary.per_step_submitted_sqls -%}
{% for sql_data in summary.per_step_submitted_sqls %}
* `{{ sql_data["alias"] }}` {{ summary.query_plan.steps[loop.index0].step_initial_thought }}
```sql
{{ sql_data["sql"] }}
```
{% endfor -%}
{% endif -%}
{%- endif -%}
{%- endmacro -%}
"""
_MACROS_TEMPLATE = env.from_string(_MACROS)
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
            extract_final_reasoning(step_result.linking_trace.messages)
            for step_result in reversed(results.step_results)
            if step_result.linking_trace
            if step_result.linking_trace.messages
        ),
        None,
    )

    summary.last_sql_reasoning = next(
        (
            extract_final_reasoning(step_result.sql_trace.messages)
            for step_result in reversed(results.step_results)
            if step_result.sql_trace
            if step_result.sql_trace.messages
        ),
        None,
    )

    return summary


def extract_final_reasoning(messages: Sequence[AnyMessage]) -> str:
    """Extracts the content of the last <reasoning> block from the last AI message."""
    for m in reversed(messages):
        if m.type != "ai" or not m.text:
            continue
        text = m.text
        match = re.search(r"<reasoning\b[^>]*>(.*?)(?:</reasoning>|$)", text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else text.strip()
    return ""
